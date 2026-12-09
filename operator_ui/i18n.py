"""Live Chinese/English translation for the Novalink UI."""
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
import tkinter as tk
from tkinter import messagebox, font

LANGUAGE_PATH = Path(__file__).resolve().parents[1] / 'config/ui.local.json'
TRANSLATIONS = {
'设备状态':'Device Status', '遥操设置':'Teleop Settings', '数据采集':'Data Collection',
'数据转换':'Data Conversion', '模型训练':'Model Training', '模型推理':'Model Inference',
'手动控制':'Manual Control', '灵巧复合机器人工作台':'Mobile Manipulation Workbench',
'Novalink 工作台':'NovaLink Workbench', 'Nova 移动操作平台':'Nova Mobile Manipulation Platform',
'运行日志':'Run Log', '保存设置':'Save Settings', '恢复初始设置':'Restore Defaults',
'遥操模式':'Teleop Mode', '顶部相机 SN':'Top Camera SN', '腕部相机 SN':'Wrist Camera SN',
'顶部相机':'Top Camera', '腕部相机':'Wrist Camera', '等待画面':'Waiting for video',
'有画面':'Live', '相机宽度（像素）':'Camera Width (px)', '相机高度（像素）':'Camera Height (px)',
'相机采流帧率':'Camera FPS', '数据保存频率（Hz）':'Recording Rate (Hz)',
'底盘线速度（mm/s）':'Base Linear Speed (mm/s)', '底盘角速度（°/s）':'Base Angular Speed (°/s)',
'机械臂执行速度倍率（%）':'Arm Speed (%)', '任务提示词':'Task Prompt',
'数据保存路径':'Data Save Path', '选择目录':'Browse',
'机械臂、夹爪与底盘，支持数据采集。':'Arm, gripper and mobile base. Recording supported.',
'机械臂与夹爪，禁用摇杆驱动底盘。':'Arm and gripper. Base joystick disabled.',
'机械臂、夹爪、底盘与升降台，支持数据采集。':'Arm, gripper, base and lift. Recording supported.',
'启动遥操':'Start Teleop', '停止遥操':'Stop Teleop', '机械臂与夹爪回初始位':'Home Arm & Gripper',
'升降台回最高点':'Home Lift to Top', '开始录制':'Start Recording', '结束并保存':'Stop & Save',
'启动后在 Quest 上按 A 接管。回位前请先停止遥操。':'Press A on Quest after starting. Stop teleop before homing.',
'遥操未启动':'Teleop not started', '等待 Quest 按 A 激活':'Waiting for Quest A',
'正在准备':'Preparing', '可以录制':'Ready to record', '录制中':'Recording', '正在保存':'Saving',
'正在停止':'Stopping', '正在回位':'Homing', '任务执行完成':'Task completed',
'采集异常，查看日志':'Recording error; see log', '暂无已保存回合':'No saved episodes',
'关节':'Joint', '末端':'Cartesian', '机械臂基座坐标系':'Arm Base Coordinates',
'底盘摇杆':'Base Joystick', '升降台上升':'Lift Up', '升降台下降':'Lift Down',
'夹爪张开':'Open Gripper', '夹爪闭合':'Close Gripper',
'进入手动控制':'Enable Manual', '退出手动控制':'Exit Manual', '未接管':'Not enabled',
'已接管，按住控件操作':'Enabled; hold a control to move',
'正在退出手动控制':'Exiting manual control', '手动速度（接管时应用）':'Manual Speed (applied on enable)',
'底盘线速度 mm/s':'Linear Speed mm/s', '底盘角速度 °/s':'Angular Speed °/s',
'机械臂执行倍率 %':'Arm Speed %', '手动控制异常，请查看运行日志':'Manual control error; see log',
'LeRobot 数据集目录':'LeRobot Dataset', 'LeRobot 输出目录':'LeRobot Output',
'训练输出目录':'Training Output', '训练步数':'Training Steps', '数据加载进程数':'Data Workers',
'预训练模型路径或仓库':'Pretrained Model', '原始数据目录':'Raw Data Directory',
'模型权重目录':'Model Checkpoint', '数据集元信息目录（可留空）':'Dataset Metadata (optional)',
'启动':'Start', '停止':'Stop', '未启动':'Not started', '运行中':'Running', '停止中':'Stopping',
'已完成':'Completed', '已停止':'Stopped', '查看运行日志':'View Run Log',
'确认当前阶段（Enter）':'Confirm Stage (Enter)',
'使用本机 ACT 训练，Loss 与预计剩余时间按真实日志更新。':'Local ACT training. Loss and ETA update from training logs.',
'实机推理。先查看设备状态页日志中的阶段提示，再确认继续；停止会退出推理进程。':'Live inference. Read stage prompts in the Run Log before confirming. Stop exits inference.',
'转换成功的原始轨迹为 LeRobot v3 数据集。输出请使用新目录；任务提示词和频率沿用当前采集配置。':'Convert completed episodes to LeRobot v3. Use a new output directory; prompt and FPS follow recording settings.',
'ACT · 等待真实训练日志':'ACT · Waiting for training logs',
'正在加载 ACT · 预计剩余时间估算中':'Loading ACT · Estimating remaining time',
'正在统计轨迹':'Counting episodes', '等待训练日志':'Waiting for training logs',
'参数无效':'Invalid Parameters', '启动失败':'Start Failed', '确认失败':'Confirmation Failed',
'保存失败':'Save Failed', '恢复失败':'Restore Failed', '回位启动失败':'Homing Failed',
'设置已保存':'Settings Saved', '下次启动遥操时生效。':'Changes apply on the next teleop start.',
'确认现场安全':'Confirm Safe Conditions', '设备正在使用':'Device Busy', '实机推理':'Live Inference',
'确认阶段':'Confirm Stage', '速度设置无效':'Invalid Speed', '手动控制启动失败':'Manual Control Failed',
'遥操仍在运行':'Teleop Running', '将恢复遥操模式、相机分辨率、采流和保存频率，以及三项速度。继续？':'Restore teleop mode, camera resolution, camera/recording rates and all three speeds?',
'确认运动范围内无人、无障碍且急停可及？':'Confirm the motion area is clear and the emergency stop is accessible?',
'已阅读运行日志的当前阶段提示，并确认现场允许继续？':'Have you read the current stage prompt and confirmed it is safe to continue?',
'确认设备运动范围安全、急停可及，启动实机推理？阶段确认仍需手动操作。':'Start live inference? Confirm the area is clear and emergency stop is accessible. Stage confirmation remains manual.',
'请先停止当前任务并等待退出。':'Stop the current task and wait for it to exit.',
'请先结束并保存录制，再停止遥操。':'Finish and save the recording, then stop teleop.',
'请先结束板端正在运行的遥操、推理、回放或回零。':'Stop the active teleop, inference, replay or homing task first.',
'训练参数必须为正整数':'Training parameters must be positive integers.',
'权重目录缺少 config.json':'Checkpoint directory is missing config.json.',
'数据集需有 meta/info.json，输出须为新目录':'Dataset must contain meta/info.json; output must be a new directory.',
'推理模型与权重配置类型不一致':'Selected policy does not match the checkpoint type.',
'原始数据目录不存在或没有轨迹元信息':'Raw data directory does not exist or has no episode metadata.',
'转换输出请指定尚不存在的新目录':'Choose a new conversion output directory.',
'训练输出请指定尚不存在的新目录':'Choose a new training output directory.',
'训练数据目录缺少 meta/info.json':'Training dataset is missing meta/info.json.',
'数据集元信息目录缺少 meta/info.json':'Dataset metadata directory is missing meta/info.json.',
'请填写预训练模型':'Enter a pretrained model.',
'请通过 operator_ui/start.sh 启动工作台':'Launch the workbench using operator_ui/start.sh.',
'请通过 operator_ui/start.sh 启动':'Launch using operator_ui/start.sh.',
'速度须为正数，线速度和机械臂倍率须为整数，倍率范围为 1–100%。':'Speeds must be positive. Linear speed and arm percentage must be integers; arm speed must be 1–100%.',
}
PATTERNS = (
(r'遥操已退出 \((.*?)\)', r'Teleop exited (\1)'),
(r'任务失败 \((.*?)\)，查看日志', r'Task failed (\1); see log'),
(r'失败 \((.*?)\)', r'Failed (\1)'),
(r'最近保存  (.*)', r'Last saved  \1'),
(r'(\d+) 秒', r'\1 s'),
(r'已处理 (.*?) / (.*?) 条', r'Processed \1 / \2 episodes'),
)

class Language:
    def __init__(self, root, sidebar):
        self.root = root
        self.widgets = {}
        self.canvas_text = {}
        try:
            value = json.loads(LANGUAGE_PATH.read_text())
            self.code = value.get('language', 'zh')
        except (OSError, ValueError, AttributeError):
            self.code = 'zh'
        if self.code not in ('zh', 'en'):
            self.code = 'zh'
        self.sidebar = sidebar
        controls = tk.Frame(sidebar, bg='#152641')
        controls.pack(side='bottom', fill='x', padx=12, pady=12)
        self.buttons = {}
        for code, label in (('zh', 'CN'), ('en', 'EN')):
            button = tk.Button(controls, text=label, width=4, relief='flat',
                               command=lambda selected=code: self.set(selected))
            button.pack(side='left', padx=3)
            self.buttons[code] = button
        self.install_dialogs()
        self.refresh()

    def tr(self, text):
        if self.code == 'zh' or not isinstance(text, str):
            return text
        if text in TRANSLATIONS:
            return TRANSLATIONS[text]
        for pattern, replacement in PATTERNS:
            if re.fullmatch(pattern, text):
                return re.sub(pattern, replacement, text)
        if text.startswith('Step ') and '预计剩余' in text:
            return text.replace('预计剩余', 'ETA').replace('估算中', 'estimating').replace('时', 'h ').replace('分', 'm')
        if text.startswith('遥操  '):
            text = text.replace('遥操  ', 'Teleop  ', 1).replace('顶部相机  ', 'Top Camera  ').replace('腕部相机  ', 'Wrist Camera  ')
            for source, target in sorted(TRANSLATIONS.items(), key=lambda pair:len(pair[0]), reverse=True):
                if source in text:
                    text = text.replace(source, target)
            return text
        if '。请确认运动范围内无人员和障碍、急停可及。继续？' in text:
            return text.replace('升降台将上升到最高限位', 'The lift will move to the top limit').replace('机械臂将回到训练标准位，夹爪将张开','The arm will return to its training pose and the gripper will open').replace('。请确认运动范围内无人员和障碍、急停可及。继续？','. Confirm the motion area is clear and emergency stop is accessible. Continue?')
        return text

    def install_dialogs(self):
        for name in ('showinfo', 'showerror', 'showwarning', 'askyesno'):
            original = getattr(messagebox, name)
            original = getattr(original, '_language_original', original)
            def translated(title=None, message=None, _original=original, **options):
                return _original(self.tr(title), self.tr(message), **options)
            translated._language_original = original
            setattr(messagebox, name, translated)

    def register(self, widget):
        if widget not in self.widgets and 'text' in widget.keys():
            source = widget.cget('text')
            self.widgets[widget] = source
            original = widget.configure
            def configure(cnf=None, **kwargs):
                if isinstance(cnf, dict):
                    cnf = dict(cnf)
                    if 'text' in cnf:
                        self.widgets[widget] = cnf['text']
                        cnf['text'] = self.tr(cnf['text'])
                if 'text' in kwargs:
                    self.widgets[widget] = kwargs['text']
                    kwargs['text'] = self.tr(kwargs['text'])
                return original(cnf, **kwargs)
            widget.configure = widget.config = configure
            original(text=self.tr(source))
        if isinstance(widget, tk.Canvas) and not hasattr(widget, '_language_canvas'):
            original = widget.create_text
            def create_text(*args, **kwargs):
                source = kwargs.get('text', '')
                kwargs['text'] = self.tr(source)
                item = original(*args, **kwargs)
                self.canvas_text[(widget, item)] = source
                return item
            widget.create_text = create_text
            widget._language_canvas = True
        for child in widget.winfo_children():
            self.register(child)

    def refresh(self):
        self.register(self.root)
        self.root.title(self.tr('Novalink 工作台'))
        self.style()
        self.root.after(200, self.refresh)

    def style(self):
        self.sidebar.configure(width=245 if self.code == "en" else 180)
        for child in self.sidebar.winfo_children():
            if isinstance(child, tk.Button):
                family = font.Font(root=self.root, font=child.cget("font")).actual("family")
                child.configure(font=(family, 14 if self.code == "en" else 16))
        for code, button in self.buttons.items():
            button.configure(bg='#2053a0' if self.code == code else '#243854', fg='white')

    def set(self, code):
        self.code = code
        self.register(self.root)
        for widget, source in list(self.widgets.items()):
            if widget.winfo_exists():
                widget.configure(text=source)
        for (canvas, item), source in list(self.canvas_text.items()):
            if canvas.winfo_exists() and canvas.type(item):
                canvas.itemconfigure(item, text=self.tr(source))
            else:
                self.canvas_text.pop((canvas,item),None)
        self.root.title(self.tr('Novalink 工作台'))
        self.style()
        temporary = None
        try:
            with NamedTemporaryFile(mode='w', encoding='utf-8', dir=LANGUAGE_PATH.parent, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump({'language':code},stream)
            temporary.replace(LANGUAGE_PATH)
        except OSError as error:
            messagebox.showerror(self.tr('保存失败'), str(error))
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
