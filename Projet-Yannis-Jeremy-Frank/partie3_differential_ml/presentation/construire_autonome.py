"""
Produit une version AUTONOME du diaporama : un seul fichier HTML, figures
incluses en base64.

Pourquoi. `soutenance.html` référence les PNG par chemin relatif
(`../resultats/…`). C'est pratique pour travailler dans le dépôt, mais le
fichier devient inutilisable dès qu'on l'envoie seul par mail ou qu'on le copie
sur une clé — et une soutenance se joue souvent sur une machine qui n'est pas la
sienne. La version autonome n'a plus aucune dépendance externe : elle s'ouvre
dans n'importe quel navigateur, hors ligne.

Lancement :  python presentation/construire_autonome.py
Sortie    :  presentation/soutenance_autonome.html
"""

from __future__ import annotations

import base64
import mimetypes
import re
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
SOURCE = RACINE / "presentation" / "soutenance.html"
SORTIE = RACINE / "presentation" / "soutenance_autonome.html"


def en_data_uri(chemin: Path) -> str:
    """Encode un fichier image en URI `data:` autoportante."""
    type_mime = mimetypes.guess_type(chemin.name)[0] or "application/octet-stream"
    donnees = base64.b64encode(chemin.read_bytes()).decode("ascii")
    return f"data:{type_mime};base64,{donnees}"


def main() -> None:
    html = SOURCE.read_text(encoding="utf-8")
    manquantes: list[str] = []
    inclus = 0

    def remplacer(correspondance: re.Match) -> str:
        nonlocal inclus
        src = correspondance.group(1)
        if src.startswith("data:"):  # déjà inclus, idempotent
            return correspondance.group(0)
        chemin = (SOURCE.parent / src).resolve()
        if not chemin.is_file():
            manquantes.append(src)
            return correspondance.group(0)
        inclus += 1
        poids = chemin.stat().st_size / 1024
        print(f"  inclus : {src}  ({poids:.0f} Ko)")
        return f'src="{en_data_uri(chemin)}"'

    print(f"Lecture  {SOURCE.relative_to(RACINE)}")
    html = re.sub(r'src="([^"]+)"', remplacer, html)

    if manquantes:
        # On échoue bruyamment plutôt que de livrer un diaporama à trous : une
        # figure manquante ne se voit qu'au moment de projeter.
        raise FileNotFoundError(
            "Figures introuvables, diaporama non écrit : " + ", ".join(manquantes)
        )

    SORTIE.write_text(html, encoding="utf-8")
    print(f"\n{inclus} figure(s) incluse(s).")
    print(f"Écrit    {SORTIE.relative_to(RACINE)}  "
          f"({SORTIE.stat().st_size / 1024 / 1024:.1f} Mo)")
    print("\nCe fichier est autoportant : il s'ouvre seul, hors ligne, "
          "sur n'importe quelle machine.")


if __name__ == "__main__":
    main()
