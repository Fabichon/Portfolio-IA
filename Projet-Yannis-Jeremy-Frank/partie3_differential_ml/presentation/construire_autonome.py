"""
Construit les deux formes distribuables du diaporama.

1. `soutenance_autonome.html` — un seul fichier, figures incluses en base64.
   Pourquoi : `soutenance.html` référence les PNG par chemin relatif
   (`../resultats/…`), ce qui est pratique dans le dépôt mais inutilisable dès
   qu'on l'envoie seul par mail ou qu'on le copie sur une clé. Or une soutenance
   se joue souvent sur une machine qui n'est pas la sienne.

2. `soutenance.pdf` — 22 pages au format 16:9 « widescreen » (13,333 × 7,5 po),
   imprimé par Chrome en mode headless. C'est la forme à rendre, et le filet de
   sécurité si le navigateur de la salle fait des siennes.

Le PDF est produit à partir de la version AUTONOME, jamais de `soutenance.html` :
Chrome en headless charge les images de manière asynchrone, et un chemin relatif
qui n'a pas fini de se résoudre donne un PDF à figures blanches — un défaut qui
ne se voit qu'au moment de projeter. Les URI `data:` sont déjà là, elles.

Lancement :  python presentation/construire_autonome.py
             python presentation/construire_autonome.py --sans-pdf
"""

from __future__ import annotations

import base64
import mimetypes
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
SOURCE = RACINE / "presentation" / "soutenance.html"
SORTIE_HTML = RACINE / "presentation" / "soutenance_autonome.html"
SORTIE_PDF = RACINE / "presentation" / "soutenance.pdf"

# Emplacements usuels d'un navigateur Chromium, par ordre de préférence.
NAVIGATEURS = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "google-chrome",
    "chromium",
    "chromium-browser",
]

# Chrome écrit le PDF puis reste vivant (mise à jour, services en tâche de fond).
# On ne l'attend donc pas : on lui laisse ce délai, puis on le termine et on
# vérifie le fichier. Attendre sa sortie ferait boucler le script indéfiniment.
DELAI_IMPRESSION_S = 60


def en_data_uri(chemin: Path) -> str:
    """Encode un fichier image en URI `data:` autoportante."""
    type_mime = mimetypes.guess_type(chemin.name)[0] or "application/octet-stream"
    donnees = base64.b64encode(chemin.read_bytes()).decode("ascii")
    return f"data:{type_mime};base64,{donnees}"


def construire_html() -> None:
    """Écrit `soutenance_autonome.html` : le diaporama, figures incluses."""
    html = SOURCE.read_text(encoding="utf-8")
    manquantes: list[str] = []
    inclus = 0

    def remplacer(correspondance: re.Match) -> str:
        nonlocal inclus
        src = correspondance.group(1)
        if src.startswith("data:"):  # déjà inclus, l'opération est idempotente
            return correspondance.group(0)
        chemin = (SOURCE.parent / src).resolve()
        if not chemin.is_file():
            manquantes.append(src)
            return correspondance.group(0)
        inclus += 1
        print(f"  inclus : {src}  ({chemin.stat().st_size / 1024:.0f} Ko)")
        return f'src="{en_data_uri(chemin)}"'

    print(f"Lecture  {SOURCE.relative_to(RACINE)}")
    html = re.sub(r'src="([^"]+)"', remplacer, html)

    if manquantes:
        # On échoue bruyamment plutôt que de livrer un diaporama à trous : une
        # figure manquante ne se voit qu'au moment de projeter.
        raise FileNotFoundError(
            "Figures introuvables, diaporama non écrit : " + ", ".join(manquantes)
        )

    SORTIE_HTML.write_text(html, encoding="utf-8")
    print(f"{inclus} figure(s) incluse(s).")
    print(f"Écrit    {SORTIE_HTML.relative_to(RACINE)}  "
          f"({SORTIE_HTML.stat().st_size / 1024 / 1024:.1f} Mo)")


def trouver_navigateur() -> str | None:
    """Premier navigateur Chromium disponible, ou None."""
    for candidat in NAVIGATEURS:
        if Path(candidat).is_file():
            return candidat
        trouve = shutil.which(candidat)
        if trouve:
            return trouve
    return None


def exporter_pdf() -> None:
    """Imprime le diaporama autonome en PDF via Chrome headless."""
    navigateur = trouver_navigateur()
    if navigateur is None:
        print("\nAucun navigateur Chromium trouvé : PDF non produit.")
        print("Solution manuelle : ouvrir soutenance.html et taper « P ».")
        return

    print(f"\nImpression par {Path(navigateur).name}...")

    # Le dépôt vit dans iCloud Drive, dont le chemin contient espaces et
    # tildes ; Chrome les digère mal en file://. On imprime donc depuis une
    # copie placée dans un répertoire temporaire au nom neutre.
    with tempfile.TemporaryDirectory() as travail:
        travail = Path(travail)
        page = travail / "deck.html"
        pdf = travail / "deck.pdf"
        shutil.copyfile(SORTIE_HTML, page)

        processus = subprocess.Popen(
            [
                navigateur,
                "--headless",
                "--disable-gpu",
                "--no-pdf-header-footer",
                "--run-all-compositor-stages-before-draw",
                "--virtual-time-budget=10000",
                f"--user-data-dir={travail / 'profil'}",
                f"--print-to-pdf={pdf}",
                page.as_uri(),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            processus.wait(timeout=DELAI_IMPRESSION_S)
        except subprocess.TimeoutExpired:
            processus.kill()
            processus.wait()

        if not pdf.is_file():
            raise RuntimeError(
                "Chrome n'a pas produit de PDF. Repli : ouvrir soutenance.html "
                "dans un navigateur et taper « P »."
            )
        shutil.copyfile(pdf, SORTIE_PDF)

    octets = SORTIE_PDF.read_bytes()
    pages = len(re.findall(rb"/Type\s*/Page[^s]", octets))
    images = len(re.findall(rb"/Subtype\s*/Image", octets))
    # Contrôle minimal mais qui attrape le vrai risque : un PDF à figures
    # blanches se lit très bien tant qu'on ne regarde pas les figures.
    if images == 0:
        raise RuntimeError("PDF produit sans aucune figure — export invalide.")
    print(f"Écrit    {SORTIE_PDF.relative_to(RACINE)}  "
          f"({SORTIE_PDF.stat().st_size / 1024 / 1024:.1f} Mo, "
          f"{pages} pages, {images} figures)")


def main() -> None:
    construire_html()
    if "--sans-pdf" not in sys.argv:
        exporter_pdf()
    print("\nLe HTML autonome s'ouvre seul, hors ligne, sur n'importe quelle "
          "machine ; le PDF est la forme à rendre.")


if __name__ == "__main__":
    main()
