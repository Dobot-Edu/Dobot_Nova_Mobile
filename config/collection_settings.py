"""Persistent Novalink collection settings."""
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import NamedTemporaryFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = Path(__file__).with_name('collection.local.json')
DEFAULT_RAW_ROOT = PROJECT_ROOT / 'datasets' / 'raw'
DESKTOP_PROFILES = {'arm_only': 'arm_only', 'arm_base': 'full', 'arm_lift': 'test'}
LEGACY_DESKTOP_MODES = {'full': 'arm_base', 'test': 'arm_lift'}
SERIAL_KEYS = ('TOP_CAMERA_SERIAL', 'WRIST_CAMERA_SERIAL')
NUMBER_KEYS = ('CAMERA_WIDTH', 'CAMERA_HEIGHT', 'CAMERA_STREAM_FPS', 'DATASET_FPS')


def validate(values):
    result = {key: str(values.get(key, '')).strip() for key in SERIAL_KEYS}
    serials = [result[key] for key in SERIAL_KEYS]
    if not all(value.isascii() and value.isdecimal() for value in serials) or serials[0] == serials[1]:
        raise ValueError('两台相机的 SN 必须是不同的数字序列。')
    for key in NUMBER_KEYS:
        try:
            result[key] = int(str(values.get(key)))
        except ValueError:
            raise ValueError('分辨率、采流帧率和保存频率必须为正整数。') from None
        if result[key] < 1:
            raise ValueError('分辨率、采流帧率和保存频率必须为正整数。')
    if result['DATASET_FPS'] > result['CAMERA_STREAM_FPS']:
        raise ValueError('保存频率不可超过相机采流帧率。')
    for key, label in (('CHASSIS_LINEAR_SPEED_MM_S', '底盘线速度'),
                       ('ROBOT_SPEED_FACTOR', '机械臂执行速度倍率')):
        if key not in values:
            continue
        try:
            speed = int(str(values[key]))
        except ValueError:
            raise ValueError(f'{label}必须是整数。') from None
        if speed <= 0 or (key == 'ROBOT_SPEED_FACTOR' and speed > 100):
            raise ValueError(f'{label}必须为正值，机械臂倍率范围为 1–100%。')
        result[key] = speed
    if 'CHASSIS_ANGULAR_SPEED_DEG_S' in values:
        try:
            speed = Decimal(str(values['CHASSIS_ANGULAR_SPEED_DEG_S']))
            if not speed.is_finite() or speed <= 0 or speed != speed.quantize(Decimal('0.001')):
                raise ValueError
        except (InvalidOperation, ValueError):
            raise ValueError('底盘角速度必须为正数，最多三位小数。') from None
        result['CHASSIS_ANGULAR_SPEED_DEG_S'] = str(speed)
    result['TASK'] = str(values.get('TASK', '')).strip()
    if not result['TASK']:
        raise ValueError('请填写任务提示词。')
    mode = values.get('MODE')
    result['MODE'] = LEGACY_DESKTOP_MODES.get(mode, mode)
    if result['MODE'] not in DESKTOP_PROFILES:
        raise ValueError('请选择遥操模式。')
    location = str(values.get('RAW_ROOT', '')).strip()
    target = Path(location).expanduser() if location else DEFAULT_RAW_ROOT
    result['RAW_ROOT'] = str((PROJECT_ROOT / target).resolve())
    return result


def read_settings():
    try:
        values = json.loads(SETTINGS_PATH.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}
    if not isinstance(values, dict):
        raise ValueError('采集配置必须是 JSON 对象。')
    return validate(values)


def save_settings(values):
    values = validate(values)
    target = Path(values['RAW_ROOT'])
    target.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target):
        pass
    _write_settings(values)


def _write_settings(values):
    payload = json.dumps(values, ensure_ascii=False, indent=2) + '\n'
    with NamedTemporaryFile(dir=SETTINGS_PATH.parent, delete=False) as stream:
        stream.write(payload.encode('utf-8'))
    temporary = Path(stream.name)
    try:
        temporary.replace(SETTINGS_PATH)
    finally:
        temporary.unlink(missing_ok=True)


def reset_settings(defaults):
    saved = read_settings()
    if saved:
        _write_settings(validate({**saved, **defaults}))
