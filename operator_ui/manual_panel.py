import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk


from config import devices
from config.collection_settings import read_settings


class ManualPanel:
    def __init__(self, app, page):
        self.app = app
        self.intent = ('idle', None)
        self.worker = self.session = None
        self.dragging = False
        self.sequence = 0
        bar = ttk.Frame(page)
        bar.pack(fill='x')
        self.enable = ttk.Button(bar, text='进入手动控制', command=self.start)
        self.enable.pack(side='left')
        self.disable = ttk.Button(bar, text='退出手动控制', command=self.stop)
        self.disable.pack(side='left', padx=8)
        self.status = ttk.Label(bar, text='未接管')
        self.status.pack(side='left')
        body = ttk.Frame(page, padding=(0, 15))
        body.pack(fill='x')
        arm = ttk.LabelFrame(body, text='机械臂基座坐标系', padding=12)
        arm.pack(side='left', anchor='n', padx=(0, 16))
        selector = ttk.Frame(arm)
        selector.grid(row=0, column=0, columnspan=2, sticky='w')
        self.coordinates = tk.StringVar(value='末端')
        self.axes = []
        for label in ('关节', '末端'):
            ttk.Radiobutton(selector, text=label, value=label, variable=self.coordinates,
                            command=self.show_axes).pack(side='left')
        self.buttons = []
        for row in range(6):
            pair = []
            for col, sign in enumerate((-1, 1)):
                b = ttk.Button(arm)
                b.grid(row=row + 1, column=col, padx=4, pady=2)
                b.bind('<ButtonPress-1>', lambda e,i=row,d=sign: self.axis_press(i,d))
                pair.append(b)
                self.buttons.append(b)
            self.axes.append(pair)
        self.show_axes()
        for col, (label, value) in enumerate((('夹爪张开',1),('夹爪闭合',0))):
            b = ttk.Button(arm, text=label)
            b.grid(row=7, column=col, padx=4, pady=4)
            b.bind('<ButtonPress-1>', lambda e,v=value: self.grip(v))
            self.buttons.append(b)
        base = ttk.LabelFrame(body, text='底盘摇杆', padding=12)
        base.pack(side='left', anchor='n')
        self.pad = tk.Canvas(base, width=180, height=180, bg='white', highlightthickness=0)
        self.pad.pack()
        self.pad.create_oval(15,15,165,165,outline='#8ea4ba',width=2)
        self.knob = self.pad.create_oval(75,75,105,105,fill='#2465b5',outline='')
        self.pad.bind('<ButtonPress-1>', self.drag)
        self.pad.bind('<B1-Motion>', self.drag)
        lift_bar = ttk.Frame(base)
        lift_bar.pack(fill='x', pady=(8, 0))
        for label, direction in (('升降台上升', 1), ('升降台下降', -1)):
            button = ttk.Button(lift_bar, text=label, width=9)
            button.pack(side='left', padx=2)
            button.bind('<ButtonPress-1>', lambda event, value=direction: self.press('lift', value))
            self.buttons.append(button)
        self.lift_home = ttk.Button(base, text='升降台回最高点',
                                   command=lambda: app.home('lift_home'))
        self.lift_home.pack(fill='x', pady=(6, 0))
        speed_box = ttk.LabelFrame(body, text='手动速度（接管时应用）', padding=12)
        speed_box.pack(side='left', anchor='n', padx=(16, 0))
        settings = read_settings()
        self.speed_fields = []
        for row, (label, value) in enumerate((
            ('底盘线速度 mm/s', settings.get('CHASSIS_LINEAR_SPEED_MM_S', devices.CHASSIS_LINEAR_SPEED_MM_S)),
            ('底盘角速度 °/s', settings.get('CHASSIS_ANGULAR_SPEED_DEG_S', devices.CHASSIS_ANGULAR_SPEED_MDEG_S / 1000)),
            ('机械臂执行倍率 %', settings.get('ROBOT_SPEED_FACTOR', devices.ROBOT_SPEED_FACTOR)),
        )):
            ttk.Label(speed_box, text=label).grid(row=row, column=0, sticky='w', pady=3)
            field = ttk.Entry(speed_box, width=8)
            field.insert(0, str(value))
            field.grid(row=row, column=1, padx=(8, 0))
            self.speed_fields.append(field)
        app.root.bind_all('<ButtonRelease-1>', self.release, add='+')
        app.root.bind('<FocusOut>', self.focus_out, add='+')
        app.root.bind('<Unmap>', lambda e: self.release() if e.widget is app.root else None, add='+')
        self.tick()

    def show_axes(self):
        self.release() if hasattr(self, 'pad') else None
        labels = ('J1', 'J2', 'J3', 'J4', 'J5', 'J6') if self.coordinates.get() == '关节' else ('X', 'Y', 'Z', 'Rx', 'Ry', 'Rz')
        for label, (minus, plus) in zip(labels, self.axes):
            minus.configure(text=label + '−')
            plus.configure(text=label + '+')

    def axis_press(self, index, direction):
        joint = self.coordinates.get() == '关节'
        kind = 'joint' if joint else ('arm' if index < 3 else 'rotation')
        self.press(kind, direction * ((index if joint else index % 3) + 1))

    def start(self):
        if self.worker or not self.app.hardware_idle():
            return
        if not messagebox.askyesno('进入手动控制', '确认运动范围内无人、无障碍且急停可及？'):
            return
        if not self.app.hardware_idle():
            return
        try:
            speeds = [float(field.get()) for field in self.speed_fields]
            if not all(math.isfinite(value) and value > 0 for value in speeds):
                raise ValueError
            if not speeds[0].is_integer() or not speeds[2].is_integer() or speeds[2] > 100:
                raise ValueError
        except ValueError:
            messagebox.showerror('速度设置无效', '速度须为正数，线速度和机械臂倍率须为整数，倍率范围为 1–100%。')
            return
        speeds.extend((devices.ROBOT_MAX_JOINT_SPEED_DEG_S,
                       devices.ROBOT_MAX_TCP_SPEED_MM_S,
                       devices.ROBOT_MAX_TCP_ROTATION_DEG_S))
        self.session = tempfile.TemporaryDirectory(prefix='novalink-manual-')
        try:
            self.worker = subprocess.Popen(
                [os.environ['NOVA_PYTHON'], '-u', '-m', 'operator_ui.manual_worker', self.session.name, *map(str, speeds),
                 '--lift-homed-at', str(self.app.lift_homed_at)],
                cwd=Path(__file__).resolve().parents[1], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace')
        except (OSError, KeyError) as error:
            self.session.cleanup()
            messagebox.showerror('手动控制启动失败', str(error))
            return
        threading.Thread(target=self.app.read_log,args=(self.worker.stdout,),daemon=True).start()
        self.status.configure(text='已接管，按住控件操作')
        self.app.lift_homed_at = -1
        self.app.maintenance = self.worker

    def press(self, kind, value):
        if self.worker is not None and self.worker.poll() is None:
            self.intent = kind, value
            self.publish()

    def grip(self, value):
        self.sequence += 1
        self.press('gripper',[self.sequence,value])

    def drag(self, event):
        if self.worker is None:
            return
        x,y = (event.x-90)/75,(90-event.y)/75
        scale=max(1,(x*x+y*y)**0.5)
        x,y=x/scale,y/scale
        self.press('base',[x,y])
        self.pad.coords(self.knob,75+75*x,75-75*y,105+75*x,105-75*y)

    def release(self, _event=None):
        self.intent = ('idle',None)
        self.pad.coords(self.knob,75,75,105,105)
        self.publish()

    def focus_out(self, _event):
        self.app.root.after_idle(self.release_if_unfocused)

    def release_if_unfocused(self):
        if self.app.root.focus_displayof() is None:
            self.release()

    def stop(self):
        self.release()
        if self.worker:
            (Path(self.session.name)/'finish').touch()
            self.status.configure(text='正在退出手动控制')

    def publish(self):
        if self.worker is not None and self.worker.poll() is None:
            folder=Path(self.session.name)
            pending=folder/'intent.tmp'
            pending.write_text(json.dumps([time.monotonic(),*self.intent]),encoding='ascii')
            pending.replace(folder/'intent')

    def tick(self):
        if self.worker is not None and (code := self.worker.poll()) is not None:
            self.worker=None
            self.session.cleanup()
            self.release()
            self.status.configure(text='未接管' if code==0 else '手动控制异常，请查看运行日志')
        active=self.worker is not None
        self.enable.configure(state='disabled' if active or self.app.process or self.app.maintenance else 'normal')
        self.lift_home.configure(state=self.enable.cget('state'))
        self.disable.configure(state='normal' if active else 'disabled')
        for field in self.speed_fields:
            field.configure(state='disabled' if active else 'normal')
        for b in self.buttons:
            b.configure(state='normal' if active else 'disabled')
        self.publish()
        self.app.root.after(40,self.tick)
