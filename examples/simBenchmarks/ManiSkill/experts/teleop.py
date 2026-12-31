"""交互示范。桌面调用上游 Viewer，远程用逐步控制或标准输入，三者共用 RecordEpisode。"""
import base64
import json
import secrets
import sys
from time import monotonic
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path

import gymnasium as gym
import numpy as np

from starVLA.simulation import maniskill as ms

from .official import viewer_solver


def _image(tensor):
    from PIL import Image
    out = BytesIO()
    Image.fromarray(tensor[0].cpu().numpy()).save(out, format="JPEG", quality=92)
    return base64.b64encode(out.getvalue()).decode("ascii")


def _action(space, values):
    box = gym.spaces.flatten_space(space)
    action = np.asarray(values, dtype=box.dtype)
    if not np.isfinite(action).all() or not box.contains(action):
        raise ValueError("动作形状或取值超出环境控制范围")
    return gym.spaces.unflatten(space, action)


class _Request(BaseHTTPRequestHandler):
    """只提供固定页面和当前回合。令牌在 URL 片段中，浏览器通过请求头发送。"""
    timeout = 10

    def log_message(self, *args):
        pass

    def reply(self, status, body, mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        page = Path(__file__).parents[1] / "gallery/teleop.html"
        self.reply(200, page.read_bytes(), "text/html")

    def do_POST(self):
        token = self.headers.get("X-Session", "")
        if self.path != "/control" or not token.isascii() or not secrets.compare_digest(token, self.server.token):
            return self.send_error(403)
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= 8192:
                raise ValueError("请求长度无效")
            data = json.loads(self.rfile.read(n))
            if not isinstance(data, dict):
                raise ValueError("请求必须是对象")
            response = self.server.command(data)
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            self.reply(400, json.dumps(dict(error=str(exc))).encode())
        else:
            self.reply(200, json.dumps(response, allow_nan=False).encode())


class _Web(HTTPServer):
    """仿真与请求在同一线程串行推进，不在操作者思考时录入空动作。"""
    def __init__(self, cfg):
        super().__init__(("127.0.0.1", cfg["teleop_port"]), _Request)
        self.cfg = cfg
        self.token = secrets.token_urlsafe(24)
        self.revision = self.saved = 0
        print(f"遥操作 http://127.0.0.1:{self.server_port}/#{self.token}", flush=True)

    def run(self, rec, seed):
        self.rec = rec
        self.seed = seed
        self.steps = 0
        self.success = False
        self.result = self.first_view = self.first_action = None
        self.layout = ms.action_layout(rec.unwrapped, self.cfg)
        if not all(np.isfinite(self.layout[k]).all() for k in ("low", "high")):
            raise ValueError("网页控件要求有限动作边界，无界控制器请使用 --teleop-input")
        self.action = self.layout["neutral"].copy()
        self.revision += 1
        while self.result is None:
            self.handle_request()
        return self.result

    def command(self, msg):
        op = msg.get("op")
        if op != "view" and msg.get("revision") != self.revision:
            raise ValueError("画面已更新，请重新读取当前状态")
        if op == "step":
            repeat = msg.get("repeat", 1)
            if type(repeat) is not int or not 1 <= repeat <= 10 or self.steps + repeat > self.cfg["steps"]:
                raise ValueError("超出单次或本回合的步数预算")
            action = _action(self.rec.unwrapped.single_action_space, msg["action"])
            if self.first_action is None:
                self.first_action = monotonic()
            for _ in range(repeat):
                *_, info = self.rec.step(action)
                self.steps += 1
                self.success = bool(info["success"].item())
            self.action = np.where(self.layout["keep"], msg["action"], self.layout["neutral"])
            self.revision += 1
        elif op in ("save", "restart", "quit"):
            if op == "save" and not self.success:
                raise ValueError("任务尚未成功，不能存入训练集")
            self.result = dict(ok=op == "save", restart=op == "restart", stop=op == "quit")
            for key in ("first_view", "first_action"):
                stamp = getattr(self, key, None)
                if stamp is not None:
                    self.result[key+"_to_end_s"] = monotonic()-stamp
            self.saved += int(self.result["ok"])
            return dict(done=self.saved == self.cfg["episodes"] or op == "quit", saved=self.saved)
        elif op != "view":
            raise ValueError("未知操作")
        sensors = self.rec.unwrapped._get_obs_sensor_data()
        if self.first_view is None:
            self.first_view = monotonic()
        return dict(revision=self.revision, seed=self.seed, step=self.steps, limit=self.cfg["steps"],
                    saved=self.saved, total=self.cfg["episodes"], success=self.success,
                    robot=self.cfg["robot_type"], control=self.cfg["actual_control"], task=self.cfg["instruction"],
                    names=self.cfg["action_names"], action=self.action.tolist(), keep=self.layout["keep"].tolist(),
                    low=self.layout["low"].tolist(), high=self.layout["high"].tolist(),
                    images={k: _image(sensors[v]["rgb"]) for k, v in self.cfg["cameras"].items()})


@ms.register_solver("teleop")
class Teleoperation:
    # 传输渠道不能证明有真人操作，统计真人完成率另需操作者实验记录。
    source_type = "teleoperation"

    def __init__(self, env, cfg):
        self.stream = self.web = None
        self.limit = cfg["steps"]
        path = cfg.get("teleop_input")
        if cfg.get("teleop_port") is not None:
            self.source_type = "teleop_web"
            self.web = _Web(cfg)
        elif path:
            self.source_type = "action_stream"
            self.stream = sys.stdin if path == "-" else Path(path).open()
        else:
            self.source_type = "teleop_viewer"
            self.solve = viewer_solver(cfg)

    def close(self):
        if self.web is not None:
            self.web.server_close()
        if self.stream is not None and self.stream is not sys.stdin:
            self.stream.close()

    def __call__(self, rec, seed):
        rec.reset(seed=seed)
        if self.web is not None:
            return self.web.run(rec, seed)
        if self.stream is None:
            # Gymnasium 1.x 不再自动转发这些接口，step 必须经由原生录制器。
            for key in ("agent", "render_human"):
                if not hasattr(rec, key):
                    setattr(rec, key, getattr(rec.unwrapped, key))
            code = self.solve(rec, debug=False, vis=True)
            return dict(ok=code != "restart" and bool(rec.unwrapped.evaluate()["success"].item()),
                        restart=code == "restart", stop=code == "quit")

        space = rec.unwrapped.single_action_space
        n = gym.spaces.flatdim(space)
        print(f"seed={seed} 每行输入 {n} 维 JSON 动作，空行结束，restart 重录，quit 退出", flush=True)
        success = False
        for i, line in enumerate(self.stream):
            text = line.strip()
            if text in ("", "restart", "quit"):
                return dict(ok=success and text != "restart", restart=text == "restart", stop=text == "quit")
            if i >= self.limit:
                raise ValueError("动作超出 --steps 指定的回合预算，请用空行分隔回合")
            *_, info = rec.step(_action(space, json.loads(text)))
            success = bool(info["success"].item())
        return dict(ok=success, stop=True)
