"""Nova local desktop for Quest teleoperation and data collection."""
import fcntl
import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Tk from the board's system Python can use the installed CJK fonts.
if __name__ == '__main__' and Path(sys.executable).resolve() != Path('/usr/bin/python3').resolve():
    launcher = Path(__file__).resolve().with_name('start.sh')
    os.execv('/bin/bash', ['/bin/bash', str(launcher)])

import queue
import signal
import subprocess
import tempfile
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, font

from operator_ui.manual_panel import ManualPanel
from operator_ui.i18n import Language
from operator_ui.act_pipeline import PipelinePages

from config.paths import PROJECT_ROOT, RAW_ROOT
from config import dataset, devices
from config.collection_settings import DEFAULT_RAW_ROOT, DESKTOP_PROFILES, save_settings, read_settings, reset_settings


class Desktop:
    def __init__(self, root):
        self.root = root
        self.process = None
        self.session = None
        self.maintenance = None
        self.maintenance_script = None
        self.lift_homed_at = -1
        self.events = queue.Queue(maxsize=500)
        self.frames = {}
        self.pending = None
        self.recorded_at = None
        self.stopping = False
        root.title('Novalink 工作台')
        root.geometry('1240x800')
        root.minsize(950, 690)
        root.configure(bg='#edf2f7')
        root.protocol('WM_DELETE_WINDOW', self.close)
        families = font.families(root)
        self.font_family = next((name for name in ('Droid Sans Fallback', 'Noto Sans CJK SC')
                                 if name in families), 'sans-serif')
        for name in font.names(root):
            font.nametofont(name, root=root).configure(family=self.font_family, size=12)
        root.option_add('*Font', 'TkDefaultFont')
        self.raw_root = RAW_ROOT
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('.', font='TkDefaultFont')
        style.configure('TButton', padding=(10, 7))
        style.configure('Primary.TButton', background='#1558be', foreground='white')
        style.map('Primary.TButton', background=[('disabled', '#dce6f3'), ('active', '#124ba2')],
                  foreground=[('disabled', '#677b96')])

        header = tk.Frame(root, bg='white', padx=24, pady=14)
        header.pack(fill='x')
        tk.Label(header, text='DOBOT', font=('DejaVu Sans', 17, 'bold'), bg='white', fg='#154c9e').pack(side='left')
        tk.Label(header, text='灵巧复合机器人工作台', font=(self.font_family, 15), bg='white', fg='#253750').pack(side='left', padx=16)
        self.status = tk.Label(header, bg='#e9f1fc', fg='#154c9e', padx=13, pady=6)
        self.status.pack(side='right')

        layout = tk.Frame(root, bg='#edf2f7')
        layout.pack(fill='both', expand=True)
        sidebar = tk.Frame(layout, bg='#152641', width=180)
        sidebar.pack(side='left', fill='y')
        sidebar.pack_propagate(False)
        self.workspace = tk.Frame(layout, bg='#edf2f7')
        self.workspace.pack(side='left', fill='both', expand=True, padx=24, pady=20)
        self.pages = {}
        self.navigation = {}
        for key, title in (('status', '设备状态'), ('teleop', '遥操设置'), ('capture', '数据采集'), ('conversion', '数据转换'), ('training', '模型训练'), ('inference', '模型推理'), ('manual', '手动控制')):
            page = tk.Frame(self.workspace, bg='#edf2f7')
            self.pages[key] = page
            page_header = tk.Frame(page, bg='#edf2f7')
            page_header.pack(fill='x', pady=(0, 15))
            self.heading(page_header, title, '#edf2f7', size=21).pack(side='left')
            if key == 'teleop':
                self.reset_button = ttk.Button(page_header, text='恢复初始设置', command=self.restore_defaults)
                self.reset_button.pack(side='right')
            button = tk.Button(sidebar, text=title, font=(self.font_family, 16), anchor='w', padx=19, pady=12, borderwidth=0,
                               bg='#152641', fg='#d9e5f7', activebackground='#244670', activeforeground='white',
                               command=lambda name=key: self.show(name))
            button.pack(fill='x', padx=9, pady=(9, 0))
            self.navigation[key] = button

        overview = self.pages['status']
        overview_body = tk.Frame(overview, bg='#edf2f7')
        overview_body.pack(fill='both', expand=True)
        picture = tk.Frame(overview_body, bg='#192126', width=248)
        picture.pack(side='left', fill='y', padx=(0, 14))
        picture.pack_propagate(False)
        portrait = tk.PhotoImage(file=str(Path(__file__).resolve().parent / 'assets' / 'nova-platform.png'))
        self.portrait = portrait.subsample(3)
        tk.Label(picture, image=self.portrait, bg='#192126', bd=0).pack(expand=True)
        overview_details = tk.Frame(overview_body, bg='#edf2f7')
        overview_details.pack(side='left', fill='both', expand=True)
        summary = tk.Frame(overview_details, bg='white', padx=18, pady=14)
        summary.pack(fill='x')
        self.heading(summary, 'Nova 移动操作平台').pack(anchor='w')
        self.device_status = tk.Label(summary, bg='white', fg='#354e70', justify='left', anchor='w')
        self.device_status.pack(fill='x', pady=(8, 0))
        log_header = tk.Frame(overview_details, bg='#edf2f7')
        log_header.pack(fill='x', pady=(15, 6))
        self.heading(log_header, '运行日志', '#edf2f7').pack(side='left')
        self.clear_log_button = ttk.Button(log_header, text='Clear', command=self.clear_log)
        self.clear_log_button.pack(side='right')
        log_panel = tk.Frame(overview_details, bg='white')
        log_panel.pack(fill='both', expand=True)
        self.log = tk.Text(log_panel, height=10, wrap='word', state='disabled', relief='flat', padx=12, pady=10,
                           bg='#f9fbfe', fg='#253750')
        scroll = ttk.Scrollbar(log_panel, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self.log.pack(side='left', fill='both', expand=True)

        controls = tk.Frame(self.pages['teleop'], bg='white', padx=18, pady=18)
        controls.pack(fill='x')
        self.heading(controls, '遥操模式').pack(anchor='w')
        self.mode = ttk.Combobox(controls, values=tuple(DESKTOP_PROFILES), state='readonly', width=14)
        self.mode.set('arm_base')
        self.mode.pack(anchor='w', pady=(10, 6))
        self.mode_help = tk.Label(controls, bg='white', fg='#4b6180', justify='left')
        self.mode_help.pack(anchor='w', pady=(0, 12))
        self.mode.bind('<<ComboboxSelected>>', self.describe_mode)
        self.describe_mode()
        fields = tk.Frame(controls, bg='white')
        fields.pack(fill='x', pady=(8, 12))
        self.settings = {}
        for index, (key, title, default) in enumerate((
            ('TOP_CAMERA_SERIAL', '顶部相机 SN', devices.TOP_CAMERA_SERIAL),
            ('WRIST_CAMERA_SERIAL', '腕部相机 SN', devices.WRIST_CAMERA_SERIAL),
            ('CAMERA_WIDTH', '相机宽度（像素）', devices.CAMERA_WIDTH),
            ('CAMERA_HEIGHT', '相机高度（像素）', devices.CAMERA_HEIGHT),
            ('CAMERA_STREAM_FPS', '相机采流帧率', devices.CAMERA_STREAM_FPS),
            ('DATASET_FPS', '数据保存频率（Hz）', dataset.DATASET_FPS),
            ('CHASSIS_LINEAR_SPEED_MM_S', '底盘线速度（mm/s）', devices.CHASSIS_LINEAR_SPEED_MM_S),
            ('CHASSIS_ANGULAR_SPEED_DEG_S', '底盘角速度（°/s）', devices.CHASSIS_ANGULAR_SPEED_MDEG_S / 1000),
            ('ROBOT_SPEED_FACTOR', '机械臂执行速度倍率（%）', devices.ROBOT_SPEED_FACTOR),
        )):
            row, group = divmod(index, 2) if index < 6 else (index - 6, 2)
            tk.Label(fields, text=title, bg='white').grid(row=row, column=2*group, sticky='w', padx=(0, 8), pady=4)
            field = ttk.Entry(fields, width=13 if group < 2 else 8)
            field.insert(0, str(default))
            field.grid(row=row, column=2*group+1, sticky='w', padx=(0, 14), pady=4)
            self.settings[key] = field
        self.heading(controls, '任务提示词').pack(anchor='w')
        self.task = tk.Text(controls, height=4, wrap='word')
        self.task.insert('1.0', dataset.TASK)
        self.task.pack(fill='x', pady=(5, 10))
        self.heading(controls, '数据保存路径').pack(anchor='w')
        path_row = tk.Frame(controls, bg='white')
        path_row.pack(fill='x', pady=(5, 10))
        self.save_path = ttk.Entry(path_row)
        self.save_path.insert(0, str(self.raw_root))
        self.save_path.pack(side='left', fill='x', expand=True)
        ttk.Button(path_row, text='选择目录', command=self.choose_path).pack(side='left', padx=(8, 0))
        self.mode.set(read_settings().get('MODE', 'arm_base'))
        self.describe_mode()
        self.apply = ttk.Button(controls, text='保存设置', command=self.apply_settings, style='Primary.TButton')
        self.apply.pack(anchor='w')
        capture = self.pages['capture']
        actions = tk.Frame(capture, bg='white', padx=12, pady=10)
        actions.pack(fill='x', pady=(0, 6))
        self.launch = ttk.Button(actions, text='启动遥操', command=self.start)
        self.halt = ttk.Button(actions, text='停止遥操', command=self.stop)
        self.arm_home = ttk.Button(actions, text='机械臂与夹爪回初始位',
                                   command=lambda: self.home('arm_gripper_home'))
        self.lift_home = ttk.Button(actions, text='升降台回最高点',
                                    command=lambda: self.home('lift_home'))
        for button in (self.launch, self.halt, self.arm_home, self.lift_home):
            button.pack(side='left', padx=(0, 6))
        tk.Label(capture, text='启动后在 Quest 上按 A 接管。回位前请先停止遥操。',
                 bg='#edf2f7', fg='#4b6180').pack(anchor='w', pady=(0, 6))
        recording = tk.Frame(capture, bg='white', padx=12, pady=10)
        recording.pack(fill='x')
        self.record = ttk.Button(recording, text='开始录制', style='Primary.TButton', command=lambda: self.request('start'))
        self.record.pack(side='left', padx=(0, 8))
        self.save = ttk.Button(recording, text='结束并保存', command=lambda: self.request('stop'))
        self.save.pack(side='left')
        self.timer = tk.Label(recording, bg='white', fg='#154c9e')
        self.timer.pack(side='left', padx=10)
        self.latest = tk.Label(capture, bg='#edf2f7', fg='#354e70', anchor='w')
        self.latest.pack(fill='x', pady=(6, 0))
        cameras = tk.Frame(capture, bg='#edf2f7')
        cameras.pack(fill='both', expand=True, pady=10)
        cameras.columnconfigure((0, 1), weight=1, uniform='camera')
        cameras.rowconfigure(0, weight=1)
        self.cameras = {}
        for column, (name, title) in enumerate((('top', '顶部相机'), ('wrist', '腕部相机'))):
            panel = tk.Frame(cameras, bg='white', padx=9, pady=9)
            panel.grid(row=0, column=column, sticky='nsew', padx=(0, 5) if column == 0 else (5, 0))
            self.heading(panel, title).pack(anchor='w', pady=(0, 7))
            label = tk.Label(panel, text='等待画面', bg='#12233b', fg='#b8cbe3')
            label.pack(fill='both', expand=True)
            self.cameras[name] = label
        self.pipeline = PipelinePages(self)
        self.manual = ManualPanel(self, self.pages['manual'])
        self.language = Language(root, sidebar)
        self.show('status')
        self.refresh()

    def heading(self, parent, title, background='white', size=13):
        return tk.Label(parent, text=title, font=(self.font_family, size), bg=background, fg='#192e4c')

    def show(self, name):
        if name != "manual" and hasattr(self, "manual"):
            self.manual.release()
        for key, page in self.pages.items():
            page.pack_forget()
            self.navigation[key].configure(bg='#2053a0' if key == name else '#152641')
        self.pages[name].pack(fill='both', expand=True)
        self.active_page = name

    def describe_mode(self, _event=None):
        descriptions = {'arm_base': '机械臂、夹爪与底盘，支持数据采集。',
                        'arm_only': '机械臂与夹爪，禁用摇杆驱动底盘。',
                        'arm_lift': '机械臂、夹爪、底盘与升降台，支持数据采集。'}
        self.mode_help.configure(text=descriptions[self.mode.get()])

    def choose_path(self):
        current = Path(self.save_path.get()).expanduser()
        chosen = filedialog.askdirectory(initialdir=current if current.is_dir() else PROJECT_ROOT)
        if chosen:
            self.save_path.delete(0, 'end')
            self.save_path.insert(0, chosen)

    def restore_defaults(self):
        if not messagebox.askyesno('恢复初始设置', '将恢复遥操模式、相机分辨率、采流和保存频率，以及三项速度。继续？'):
            return
        values = {
            key: devices.COLLECTION_DEVICE_DEFAULTS[key]
            for key in ('CAMERA_WIDTH', 'CAMERA_HEIGHT', 'CAMERA_STREAM_FPS',
                        'CHASSIS_LINEAR_SPEED_MM_S', 'CHASSIS_ANGULAR_SPEED_DEG_S', 'ROBOT_SPEED_FACTOR')
        }
        values['DATASET_FPS'] = dataset.DEFAULT_DATASET_FPS
        try:
            reset_settings(dict(values, MODE='arm_base'))
        except (OSError, ValueError) as error:
            messagebox.showerror('恢复失败', str(error))
            return
        for key, value in values.items():
            field = self.settings[key]
            field.delete(0, 'end')
            field.insert(0, str(value))
        self.mode.set('arm_base')
        self.describe_mode()

    def apply_settings(self):
        values = {key: field.get() for key, field in self.settings.items()}
        values.update(TASK=self.task.get('1.0', 'end-1c'), MODE=self.mode.get(), RAW_ROOT=self.save_path.get())
        try:
            save_settings(values)
        except (ValueError, OSError) as error:
            messagebox.showerror('保存失败', str(error))
            return
        messagebox.showinfo('设置已保存', '下次启动遥操时生效。')

    def hardware_idle(self):
        if hasattr(self, "pipeline") and self.pipeline.process is not None:
            return False
        if self.process is not None or self.maintenance is not None:
            return False
        for entry in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                args = entry.read_bytes().split(b'\0')
            except OSError:
                continue
            names = {b'Dobot_Collection.run_teleop', b'Dobot_Inference.infer', b'scripts.lift_home',
                     b'operator_ui.manual_worker', b'scripts.arm_gripper_home', b'scripts.replay_episode', b'run_teleop.sh', b'run_inference.sh'}
            if any(arg.rsplit(b'/', 1)[-1] in names for arg in args):
                messagebox.showerror('设备正在使用', '请先结束板端正在运行的遥操、推理、回放或回零。')
                return False
        return True

    def home(self, script):
        if not self.hardware_idle():
            return
        motion = ('升降台将上升到最高限位' if script == 'lift_home'
                  else '机械臂将回到训练标准位，夹爪将张开')
        if not messagebox.askyesno('确认现场安全', f'{motion}。请确认运动范围内无人员和障碍、急停可及。继续？'):
            return
        if not self.hardware_idle():
            return
        if script == 'lift_home':
            self.lift_homed_at = -1
        try:
            self.maintenance = subprocess.Popen(
                [os.environ.get('NOVA_PYTHON', sys.executable), '-u', '-m', f'scripts.{script}', '--execute'],
                cwd=PROJECT_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
            )
            self.maintenance_script = script
            threading.Thread(target=self.read_log, args=(self.maintenance.stdout,), daemon=True).start()
            try:
                self.maintenance.stdin.write('HOME\n')
            finally:
                self.maintenance.stdin.close()
            self.status.configure(text='正在回位')
        except OSError as error:
            messagebox.showerror('回位启动失败', str(error))

    def start(self):
        if not self.hardware_idle():
            return
        self.raw_root = Path(read_settings().get('RAW_ROOT', DEFAULT_RAW_ROOT))
        self.session = tempfile.TemporaryDirectory(prefix='nova-desktop-')
        self.folder = Path(self.session.name)
        self.pending = None
        self.stopping = False
        self.latest.configure(text='')
        try:
            self.process = subprocess.Popen(
                ['bash', 'run_teleop.sh', DESKTOP_PROFILES[read_settings().get('MODE', 'arm_base')]], cwd=PROJECT_ROOT,
                env={**os.environ, 'NOVA_DESKTOP_SESSION': str(self.folder), 'PYTHONUNBUFFERED': '1'},
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace', start_new_session=True,
            )
        except OSError as error:
            self.session.cleanup()
            messagebox.showerror('启动失败', str(error))
            return
        threading.Thread(target=self.read_log, args=(self.process.stdout,), daemon=True).start()

    def read_log(self, output):
        with output:
            for line in output:
                try:
                    self.events.put_nowait(line)
                except queue.Full:
                    pass

    def request(self, command):
        if self.process is None or self.pending is not None:
            return
        path = self.folder / 'command.tmp'
        path.write_text(command, encoding='ascii')
        path.replace(self.folder / 'command')
        self.pending = command

    def stop(self):
        if self.process is not None and not self.stopping:
            try:
                os.killpg(self.process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            self.stopping = True

    def close(self):
        self.pipeline.save_memory()
        if self.manual.worker is not None:
            self.manual.stop()
            self.root.after(200, self.close)
            return
        if self.maintenance is not None:
            messagebox.showinfo('正在回位', '请先停止当前任务并等待退出。')
        elif self.process is not None:
            messagebox.showinfo('遥操仍在运行', '请先结束并保存录制，再停止遥操。')
        else:
            self.root.destroy()

    def clear_log(self):
        for _ in range(self.events.qsize()):
            try:
                self.events.get_nowait()
            except queue.Empty:
                break
        self.log.configure(state='normal')
        self.log.delete('1.0', 'end')
        self.log.configure(state='disabled')

    def refresh(self):
        lines = []
        while not self.events.empty():
            lines.append(self.events.get_nowait())
        if lines:
            self.log.configure(state='normal')
            self.log.insert('end', ''.join(lines))
            excess = int(self.log.index('end-1c').split('.')[0]) - 450
            if excess > 0:
                self.log.delete('1.0', f'{excess + 1}.0')
            self.log.see('end')
            self.log.configure(state='disabled')
        if self.maintenance is not None and (code := self.maintenance.poll()) is not None:
            if self.maintenance_script == 'lift_home' and code == 0:
                self.lift_homed_at = time.monotonic()
            self.maintenance_script = None
            self.maintenance = None
            self.status.configure(text='任务执行完成' if code == 0 else f'任务失败 ({code})，查看日志')
        state = 'idle'
        if self.process is not None:
            code = self.process.poll()
            if code is not None:
                self.process = None
                self.session.cleanup()
                self.status.configure(text=f'遥操已退出 ({code})')
            else:
                try:
                    state = (self.folder / 'state').read_text(encoding='ascii')
                except FileNotFoundError:
                    state = 'waiting'
                if self.pending and not (self.folder / 'command').exists():
                    self.pending = None
                labels = {'waiting': '等待 Quest 按 A 激活', 'starting': '正在准备', 'ready': '可以录制',
                          'recording': '录制中', 'saving': '正在保存', 'error': '采集异常，查看日志'}
                self.status.configure(text='正在停止' if self.stopping else labels.get(state, state))
        elif not self.status.cget('text'):
            self.status.configure(text='遥操未启动')
        busy = self.pending is not None or self.stopping
        locked = self.process is not None or self.maintenance is not None
        for button in (self.launch, self.arm_home, self.lift_home, self.apply, self.reset_button):
            button.configure(state='disabled' if locked else 'normal')
        self.mode.configure(state='disabled' if self.process else 'readonly')
        self.halt.configure(state='normal' if self.process and not busy and state not in ('recording', 'saving') else 'disabled')
        self.record.configure(state='normal' if state == 'ready' and not busy else 'disabled')
        self.save.configure(state='normal' if state == 'recording' and not busy else 'disabled')
        camera_status = {}
        for name, label in self.cameras.items():
            path = self.folder / (name + '.png') if self.process else None
            try:
                available = path is not None and time.time() - path.stat().st_mtime < 1.0
            except FileNotFoundError:
                available = False
            camera_status[name] = '有画面' if available else '等待画面'
            if self.active_page != 'capture':
                continue
            if available:
                try:
                    photo = tk.PhotoImage(file=str(path))
                    factor = max(1, (photo.width() + max(label.winfo_width(), 220) - 1) // max(label.winfo_width(), 220))
                    self.frames[name] = photo.subsample(factor) if factor > 1 else photo
                except tk.TclError:
                    continue
                label.configure(image=self.frames[name], text='')
            else:
                label.configure(image='', text='等待画面')
                self.frames.pop(name, None)
        self.device_status.configure(text=f'遥操  {self.status.cget("text")}\n'
                                     f'顶部相机  {camera_status["top"]}     腕部相机  {camera_status["wrist"]}')
        if state == 'recording':
            if self.recorded_at is None:
                self.recorded_at = time.monotonic()
            self.timer.configure(text=f'{int(time.monotonic() - self.recorded_at)} 秒')
        else:
            self.recorded_at = None
            self.timer.configure(text='')
        if state == 'ready':
            newest = max((p for p in self.raw_root.glob('*') if (p / 'metadata.json').is_file() and not p.name.endswith('.partial')),
                         key=lambda p: p.stat().st_mtime, default=None)
            self.latest.configure(text=f'最近保存  {newest.name}' if newest else '暂无已保存回合')
        self.root.after(150, self.refresh)


def main():
    lock_path = Path(os.environ.get('XDG_RUNTIME_DIR', tempfile.gettempdir())) / f'nova-desktop-{os.getuid()}.lock'
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Nova 桌面软件已经运行') from None
        root = tk.Tk(className="Novalink")
        Desktop(root)
        root.mainloop()


if __name__ == '__main__':
    main()


