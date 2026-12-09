"""Desktop pages for Nova conversion, training and interactive inference."""
import os
import codecs
import queue
from pathlib import Path
import signal
import subprocess
import threading
import tkinter as tk
from tkinter import ttk, messagebox

from config import dataset, paths, training, inference


class PipelinePages:
    def __init__(self, app):
        self.app = app
        self.process = None
        self.kind = None
        self.forms = {}
        self.launch_buttons = []
        self.stop_buttons = []
        self.labels = {}
        definitions = {
            'conversion': (
                ('source', '原始数据目录', str(paths.RAW_ROOT)),
                ('destination', 'LeRobot 输出目录', str(paths.LEROBOT_ROOT))),
            'training': (
                ('dataset', 'LeRobot 数据集目录', str(paths.LEROBOT_ROOT)),
                ('output', '训练输出目录', str(training.TRAIN_OUTPUT)),
                ('pretrained', '预训练模型路径或仓库', training.PRETRAINED_MODEL),
                ('steps', '训练步数', training.TRAIN_STEPS),
                ('batch_size', 'Batch size', training.BATCH_SIZE),
                ('num_workers', '数据加载进程数', training.NUM_WORKERS)),
            'inference': (
                ('checkpoint', '模型权重目录', str(inference.CHECKPOINT_DIR)),
                ('dataset', '数据集元信息目录（可留空）', str(inference.DATASET_META_ROOT or ''))),
        }
        for kind, fields in definitions.items():
            page = app.pages[kind]
            panel = tk.Frame(page, bg='white', padx=18, pady=18)
            panel.pack(fill='x')
            form = {}
            for row, (key, label, default) in enumerate(fields):
                tk.Label(panel, text=label, bg='white', anchor='w').grid(row=row, column=0, sticky='w', pady=5, padx=(0, 14))
                entry = ttk.Entry(panel, width=55)
                entry.insert(0, str(default))
                entry.grid(row=row, column=1, sticky='ew', pady=5)
                form[key] = entry
            panel.columnconfigure(1, weight=1)
            self.forms[kind] = form
            buttons = tk.Frame(page, bg='#edf2f7')
            buttons.pack(fill='x', pady=14)
            start = ttk.Button(buttons, text='启动', command=lambda key=kind: self.start(key))
            start.pack(side='left')
            stop = ttk.Button(buttons, text='停止', command=lambda key=kind: self.stop(key))
            stop.pack(side='left', padx=8)
            self.launch_buttons.append(start)
            self.stop_buttons.append((kind, stop))
            label = tk.Label(buttons, text='未启动', bg='#edf2f7', fg='#354e70')
            label.pack(side='left', padx=12)
            self.labels[kind] = label
            if kind == 'inference':
                self.confirm = ttk.Button(buttons, text='确认当前阶段（Enter）', command=self.send_enter)
                self.confirm.pack(side='left', padx=8)
                hint = '实机推理。先查看设备状态页日志中的阶段提示，再确认继续；停止会退出推理进程。'
            elif kind == 'training':
                hint = '使用本机 ACT 训练，Loss 与预计剩余时间按真实日志更新。'
            else:
                hint = '转换成功的原始轨迹为 LeRobot v3 数据集。输出请使用新目录；任务提示词和频率沿用当前采集配置。'
            tk.Label(page, text=hint, wraplength=760, justify='left', bg='#edf2f7', fg='#4b6180').pack(anchor='w')
            ttk.Button(page, text='查看运行日志', command=lambda: app.show('status')).pack(anchor='w', pady=12)
        self.tick()

    def build(self, kind):
        values = {key: entry.get().strip() for key, entry in self.forms[kind].items()}
        python = os.environ.get('NOVA_PYTHON')
        if not python or not Path(python).is_file():
            raise ValueError('请通过 operator_ui/start.sh 启动工作台')
        env = {**os.environ, 'PYTHONUNBUFFERED': '1'}
        if kind == 'conversion':
            source = Path(values['source']).expanduser().resolve()
            destination = Path(values['destination']).expanduser().resolve()
            if not source.is_dir() or not any((p / 'metadata.json').is_file() for p in source.iterdir()):
                raise ValueError('原始数据目录不存在或没有轨迹元信息')
            if destination.exists():
                raise ValueError('转换输出请指定尚不存在的新目录')
            return [python, '-m', 'scripts.convert_to_lerobot_v3', '--raw-root', str(source),
                    '--output-root', str(destination)], env
        if kind == 'training':
            arguments = dict(training.TRAIN_ARGUMENTS)
            root = Path(values['dataset']).expanduser().resolve()
            output = Path(values['output']).expanduser().resolve()
            if not (root / 'meta/info.json').is_file():
                raise ValueError('训练数据目录缺少 meta/info.json')
            if output.exists():
                raise ValueError('训练输出请指定尚不存在的新目录')
            for key in ('steps', 'batch_size', 'num_workers'):
                arguments[key] = int(values[key])
                if arguments[key] < 1:
                    raise ValueError('训练参数必须为正整数')
            if not values['pretrained']:
                raise ValueError('请填写预训练模型')
            arguments.update({'dataset.root': root, 'output_dir': output,
                              'policy.pretrained_path': values['pretrained'],
                              'policy.scheduler_decay_steps': arguments['steps']})
            source = paths.PROJECT_ROOT / 'Dobot_Train/lerobot-main/src'
            env['PYTHONPATH'] = str(source) + os.pathsep + env.get('PYTHONPATH', '')
            argv = [python, '-m', 'lerobot.scripts.lerobot_train']
            argv.extend(f'--{key}={str(value).lower() if isinstance(value, bool) else value}'
                        for key, value in arguments.items())
            return argv, env
        checkpoint = Path(values['checkpoint']).expanduser().resolve()
        if not (checkpoint / 'config.json').is_file():
            raise ValueError('权重目录缺少 config.json')
        env.update(NOVA_CHECKPOINT=str(checkpoint), NOVA_INFERENCE_PYTHON=python, NOVA_EXECUTE='1')
        if values['dataset']:
            root = Path(values['dataset']).expanduser().resolve()
            if not (root / 'meta/info.json').is_file():
                raise ValueError('数据集元信息目录缺少 meta/info.json')
            env['NOVA_DATASET_ROOT'] = str(root)
        else:
            env.pop('NOVA_DATASET_ROOT', None)
        return ['bash', 'run_inference.sh'], env

    def start(self, kind):
        if not self.app.hardware_idle():
            return
        try:
            argv, env = self.build(kind)
        except (ValueError, OSError) as error:
            messagebox.showerror('参数无效', str(error))
            return
        if kind == 'inference' and not messagebox.askyesno('实机推理', '确认设备运动范围安全、急停可及，启动实机推理？阶段确认仍需手动操作。'):
            return
        if not self.app.hardware_idle():
            return
        try:
            self.process = subprocess.Popen(
                argv, cwd=paths.PROJECT_ROOT, env=env,
                stdin=subprocess.PIPE if kind == 'inference' else subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace', start_new_session=True)
        except OSError as error:
            messagebox.showerror('启动失败', str(error))
            return
        self.kind = kind
        self.stopping = False
        self.app.maintenance = self.process
        self.app.maintenance_script = kind
        self.labels[kind].configure(text='运行中')
        threading.Thread(target=self.read_output, args=(self.process.stdout,), daemon=True).start()

    def read_output(self, output):
        decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        with output:
            while chunk := os.read(output.fileno(), 4096):
                text = decoder.decode(chunk)
                try:
                    self.app.events.put_nowait(text)
                except queue.Full:
                    pass
            remaining = decoder.decode(b'', final=True)
            if remaining:
                try:
                    self.app.events.put_nowait(remaining)
                except queue.Full:
                    pass

    def stop(self, kind):
        if self.process is None or self.kind != kind:
            return
        try:
            os.killpg(self.process.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        self.stopping = True
        self.labels[kind].configure(text='停止中')
        self.app.root.after(20000, self.force_stop, self.process)

    def force_stop(self, process):
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def send_enter(self):
        if self.process is None or self.kind != 'inference' or self.process.poll() is not None:
            return
        if not messagebox.askyesno('确认阶段', '已阅读运行日志的当前阶段提示，并确认现场允许继续？'):
            return
        try:
            self.process.stdin.write(chr(10))
            self.process.stdin.flush()
        except (OSError, ValueError) as error:
            messagebox.showerror('确认失败', str(error))

    def tick(self):
        if self.process is not None and (code := self.process.poll()) is not None:
            kind = self.kind
            self.labels[kind].configure(text='已停止' if self.stopping else ('已完成' if code == 0 else f'失败 ({code})'))
            self.process = None
            self.kind = None
        locked = self.app.process is not None or self.app.maintenance is not None or self.process is not None
        for button in self.launch_buttons:
            button.configure(state='disabled' if locked else 'normal')
        for kind, button in self.stop_buttons:
            button.configure(state='normal' if self.process is not None and self.kind == kind and not self.stopping else 'disabled')
        for kind, form in self.forms.items():
            for entry in form.values():
                entry.configure(state='disabled' if locked else 'normal')
        self.confirm.configure(state='normal' if self.kind == 'inference' and not self.stopping else 'disabled')
        self.app.root.after(200, self.tick)
