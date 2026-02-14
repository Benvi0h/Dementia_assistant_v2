from dynaconf import Dynaconf
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
settings_file = os.path.join(BASE_DIR, "settings.toml")
secrets_file = os.path.join(BASE_DIR, ".secrets.toml")
 
settings : Dynaconf | None = Dynaconf(
    settings_files = [settings_file, secrets_file],
)

