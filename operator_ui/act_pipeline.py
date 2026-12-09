"""ACT defaults and task telemetry for the desktop pipeline pages."""
import json
import math
import os
from pathlib import Path
import queue
import re
import time
from collections import deque
from tkinter import ttk
import tkinter as tk

from operator_ui.pipeline import PipelinePages as BasePages
from config import paths, dataset
from tempfile import NamedTemporaryFile

MEMORY_PATH = paths.PROJECT_ROOT / "config/pipeline.local.json"


def number(value):
    value = value.replace(',', '')
    scale = {'k': 1000, 'm': 1000000}.get(value[-1:].lower(), 1)
    return float(value[:-1] if scale != 1 else value) * scale


class PipelinePages(BasePages):
    def __init__(self, app):
        self.telemetry = queue.Queue()
        self.samples = deque(maxlen=30)
        self.losses = deque(maxlen=1000)
        self.total_steps = 30000
        self.monitor_ready = False
        super().__init__(app)
        entry = self.forms['training']['output']
        entry.delete(0, 'end')
        entry.insert(0, str(paths.OUTPUTS_DIR / 'train/act_nova'))
        unused = self.forms['training'].pop('pretrained')
        row = unused.grid_info()['row']
        unused.destroy()
        for widget in app.pages['training'].winfo_children()[1].winfo_children():
            if widget.grid_info().get('row') == row and widget.grid_info().get('column') == 0:
                widget.destroy()
        self.policy = ttk.Combobox(app.pages['inference'], values=('ACT', 'π0.5'), state='readonly')
        self.policy.set('ACT')
        checkpoint = self.forms['inference']['checkpoint']
        checkpoint.delete(0, 'end')
        checkpoint.insert(0, str(paths.OUTPUTS_DIR / 'train/act_nova/checkpoints/last/pretrained_model'))
        self.policy.pack(anchor='w', pady=8)
        self.progress = ttk.Progressbar(app.pages['conversion'], maximum=1)
        self.progress.pack(fill='x', pady=6)
        self.progress_label = ttk.Label(app.pages['conversion'], text='已处理 0 / — 条')
        self.progress_label.pack(anchor='w')
        self.training_label = ttk.Label(app.pages['training'], text='ACT · 等待真实训练日志')
        self.training_label.pack(anchor='w', pady=6)
        self.chart = tk.Canvas(app.pages['training'], bg='white', height=180, highlightthickness=0)
        self.chart.pack(fill='x')
        self.chart.bind('<Configure>', lambda event: self.draw_loss())
        self.restore_memory()
        self.last_memory = self.memory_snapshot()
        self.monitor_ready = True

    def memory_snapshot(self):
        return {
            'forms': {kind: {key: field.get() for key, field in form.items()}
                      for kind, form in self.forms.items()},
            'policy': self.policy.get(),
        }

    def restore_memory(self):
        try:
            saved = json.loads(MEMORY_PATH.read_text(encoding='utf-8'))
            if not isinstance(saved, dict):
                return
            forms = saved.get('forms', {})
            if isinstance(forms, dict):
                for kind, form in self.forms.items():
                    values = forms.get(kind, {})
                    if not isinstance(values, dict):
                        continue
                    for key, field in form.items():
                        value = values.get(key)
                        if isinstance(value, str):
                            field.delete(0, 'end')
                            field.insert(0, value)
            if saved.get('policy') in ('ACT', 'π0.5'):
                self.policy.set(saved['policy'])
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as error:
            self.app.events.put_nowait(f'[参数记忆] 读取失败：{error}\n')

    def save_memory(self):
        current = self.memory_snapshot()
        if current == self.last_memory:
            return
        temporary = None
        try:
            with NamedTemporaryFile(dir=MEMORY_PATH.parent, mode='w', encoding='utf-8', delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(current, stream, ensure_ascii=False, indent=2)
            temporary.replace(MEMORY_PATH)
            self.last_memory = current
        except OSError as error:
            self.app.events.put_nowait(f'[参数记忆] 保存失败：{error}\n')
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def build(self, kind):
        if kind == 'training':
            values = {key: field.get().strip() for key, field in self.forms[kind].items()}
            root = Path(values['dataset']).expanduser().resolve()
            output = Path(values['output']).expanduser().resolve()
            python = os.environ.get('NOVA_PYTHON')
            if not python or not Path(python).is_file():
                raise ValueError('请通过 operator_ui/start.sh 启动')
            if not (root / 'meta/info.json').is_file() or output.exists():
                raise ValueError('数据集需有 meta/info.json，输出须为新目录')
            args = {
                'policy.type': 'act', 'policy.device': 'cuda',
                'policy.repo_id': 'local/act_nova', 'policy.push_to_hub': False,
                'policy.chunk_size': 25, 'policy.n_action_steps': 25,
                'dataset.repo_id': dataset.DATASET_REPO_ID, 'dataset.root': root,
                'dataset.video_backend': 'pyav', 'output_dir': output,
                'save_freq': 5000, 'log_freq': 20, 'wandb.enable': False,
                'job_name': 'act_nova',
            }
            for key in ('steps', 'batch_size', 'num_workers'):
                args[key] = int(values[key])
                if args[key] < 1:
                    raise ValueError('训练参数必须为正整数')
            self.total_steps = args['steps']
            env = {**os.environ, 'PYTHONUNBUFFERED': '1'}
            env['PYTHONPATH'] = str(paths.PROJECT_ROOT / 'Dobot_Train/lerobot-main/src') + os.pathsep + env.get('PYTHONPATH', '')
            return [python, '-m', 'lerobot.scripts.lerobot_train',
                    *[f'--{key}={str(value).lower() if isinstance(value, bool) else value}' for key, value in args.items()]], env
        if kind == 'inference':
            checkpoint = Path(self.forms[kind]['checkpoint'].get()).expanduser()
            expected = 'act' if self.policy.get() == 'ACT' else 'pi05'
            if not (checkpoint / 'config.json').is_file():
                raise ValueError('权重目录缺少 config.json')
            if json.loads((checkpoint / 'config.json').read_text()).get('type') != expected:
                raise ValueError('推理模型与权重配置类型不一致')
        argv, env = super().build(kind)
        if kind == 'inference' and self.policy.get() == 'ACT':
            argv = ['bash', 'run_act_inference.sh']
            env['NOVA_ACT_EXECUTE'] = '1'
        return argv, env

    def start(self, kind):
        previous = self.process
        super().start(kind)
        if self.process is not None and self.process is not previous:
            if kind == 'training':
                self.samples.clear()
                self.losses.clear()
                self.draw_loss()
                self.training_label.configure(text='正在加载 ACT · 预计剩余时间估算中')
            elif kind == 'conversion':
                self.progress.configure(maximum=1, value=0)
                self.progress_label.configure(text='正在统计轨迹')

    def read_output(self, output):
        import codecs
        decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        pending = ''
        kind = self.kind
        with output:
            while chunk := os.read(output.fileno(), 4096):
                text = decoder.decode(chunk)
                try:
                    self.app.events.put_nowait(text)
                except queue.Full:
                    pass
                pending += text
                while chr(10) in pending:
                    line, pending = pending.split(chr(10), 1)
                    self.telemetry.put((kind, line, time.monotonic()))

    def update_metrics(self, kind, line, now):
        if kind == 'conversion':
            match = re.search(r'\[(开始|转换) (\d+)/(\d+)\]', line)
            if match:
                phase, count, total = match.groups()
                done = int(count) - (phase == '开始')
                self.progress.configure(maximum=int(total), value=done)
                self.progress_label.configure(text=f'已处理 {done} / {total} 条')
        if kind == 'training':
            step = re.search(r'\bstep[: ]+([\d.,]+[kKmM]?)', line)
            loss = re.search(r'\bloss[: ]+([\d.eE+-]+)', line)
            if not step or not loss:
                return
            current, value = number(step.group(1)), float(loss.group(1))
            if not math.isfinite(value):
                return
            self.losses.append((current, value))
            self.samples.append((current, now))
            eta = '估算中'
            if len(self.samples) > 1 and current > self.samples[0][0]:
                first, started = self.samples[0]
                seconds = max(0, self.total_steps-current)*(now-started)/(current-first)
                eta = f'{int(seconds//3600)}时{int(seconds%3600//60)}分'
            self.training_label.configure(text=f'Step {int(current)}/{self.total_steps}    Loss {value:.4g}    预计剩余 {eta}')
            self.draw_loss()

    def draw_loss(self):
        self.chart.delete('all')
        width = max(300, self.chart.winfo_width())
        height = int(self.chart.cget('height'))
        left, right, top, bottom = 76, width - 30, 36, height - 42
        axis_color, grid_color, label_color = '#a7b8cc', '#e8eef5', '#657d98'
        self.chart.create_text(left, 10, anchor='nw', text='Loss', fill=label_color)
        self.chart.create_text((left + right) / 2, height - 9, text='Step', fill=label_color)
        maximum_step = max(1, self.total_steps, max((step for step, _ in self.losses), default=0))
        losses = [loss for _, loss in self.losses]
        minimum = min(losses, default=0)
        maximum = max(losses, default=1)
        span = maximum - minimum
        padding = span * 0.08 if span > 0 else max(abs(maximum) * 0.1, 0.1)
        low, high = minimum - padding, maximum + padding
        if minimum >= 0:
            low = max(0, low)
        def loss_label(value):
            if value and (abs(value) < 0.001 or abs(value) >= 10000):
                return f'{value:.1e}'
            return f'{value:.3g}'
        for tick in range(6):
            fraction = tick / 5
            x = left + (right - left) * fraction
            y = bottom - (bottom - top) * fraction
            step = maximum_step * fraction
            value = low + (high - low) * fraction
            self.chart.create_line(x, top, x, bottom, fill=grid_color)
            self.chart.create_line(left, y, right, y, fill=grid_color)
            self.chart.create_line(x, bottom, x, bottom + 4, fill=axis_color)
            self.chart.create_line(left - 4, y, left, y, fill=axis_color)
            self.chart.create_text(x, bottom + 14, text=f'{step:,.0f}', fill=label_color)
            self.chart.create_text(left - 8, y, text=loss_label(value), anchor='e', fill=label_color)
        self.chart.create_line(left, top, left, bottom, right, bottom, fill=axis_color, width=1)
        if not self.losses:
            self.chart.create_text((left+right)/2, (top+bottom)/2,
                                   text='等待训练日志', fill=label_color)
            return
        points = []
        for step, value in self.losses:
            x = left + (right - left) * step / maximum_step
            y = bottom - (bottom - top) * (value - low) / (high - low)
            points.extend((x, y))
        if len(points) >= 4:
            self.chart.create_line(*points, fill='#0877f9', width=2)
        x, y = points[-2:]
        self.chart.create_oval(x - 3, y - 3, x + 3, y + 3,
                              fill='#0877f9', outline='white')

    def tick(self):
        if self.monitor_ready:
            self.save_memory()
            while not self.telemetry.empty():
                self.update_metrics(*self.telemetry.get_nowait())
            self.policy.configure(state='disabled' if self.app.process or self.app.maintenance else 'readonly')
        super().tick()
