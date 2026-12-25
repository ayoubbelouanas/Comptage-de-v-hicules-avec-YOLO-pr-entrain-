"""Crée une clé d'accès locale sans l'afficher ni écraser un fichier existant."""
import os
import secrets

from monprojet.config import PROJECT_ROOT


def main() -> None:
    path = PROJECT_ROOT / ".env"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise SystemExit(".env existe déjà. Aucune modification effectuée.") from None
    with os.fdopen(fd, "w", encoding="utf-8") as env:
        env.write(f"PLATFORM_API_KEY={secrets.token_hex(32)}\n")
        env.write(f"GRAFANA_ADMIN_PASSWORD={secrets.token_hex(24)}\n")
    print("Clé locale créée dans .env. Conservez ce fichier hors de Git.")


if __name__ == "__main__":
    main()
