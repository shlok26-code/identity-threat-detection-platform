"""Read strict Step 12 profile configuration."""
from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass(frozen=True)
class ProfileConfig:
    input_dir: Path
    redteam_path: Path
    output_dir: Path
    dataset_mode: str
    top_n: int


def load_profile_config(path: str | Path) -> ProfileConfig:
    data = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, dict) or not isinstance(data.get('profile'), dict):
        raise ValueError('Expected profile: YAML mapping')
    payload = data['profile']
    required = {'input_dir', 'redteam_path', 'output_dir', 'dataset_mode', 'top_n'}
    if set(payload) != required:
        raise ValueError(f'Profile config keys mismatch: {sorted(required ^ set(payload))}')
    if payload['dataset_mode'] not in {'demo_fixture', 'real_lanl'}:
        raise ValueError('dataset_mode must be demo_fixture or real_lanl')
    if type(payload['top_n']) is not int or not (1 <= payload['top_n'] <= 50):
        raise ValueError('top_n must be integer 1..50')
    return ProfileConfig(Path(payload['input_dir']), Path(payload['redteam_path']),
                         Path(payload['output_dir']), payload['dataset_mode'], payload['top_n'])
