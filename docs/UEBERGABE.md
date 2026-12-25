# Übergabe an das Projekt „Restaurierung“

Stand: 25. Dezember 2026. Diese Datei fasst zusammen, was fertig ist, was offen ist, was nicht funktioniert hat, was gemessen
wurde und was entschieden ist. Einzelheiten stehen in den verlinkten Dateien.

Das Repository ist öffentlich. Angaben zur Firma und zum eigenen Rechner stehen deshalb absichtlich nicht hier.

## Wo was liegt

| | |
|---|---|
| Arbeitsstand | Branch `claude/tender-turing-clrbuz`: das Neueste, einschließlich dieser Datei |
| Geprüfter Stand | Branch `main`, Commit `39cb4a1`. Danach wurde nichts mehr übernommen |
| Neu seit `main` | `1c4b676` Masken finden ihr Ding wieder, `7b2304a` und `b69c4a4` gleiche Dinge bekommen gleiche Farben, dazu diese Übergabe |
| Bedienung | [`docs/user-guide.md`](user-guide.md) |
| Hochskalieren per Befehl | [`docs/upscale-job.md`](upscale-job.md) |
| Regeln für Agenten | [`AGENTS.md`](../AGENTS.md) |
| Messwerkzeuge | [`benchmarks/messwerkzeuge`](../benchmarks/messwerkzeuge/README.md) und [`benchmarks/zaunszene`](../benchmarks/zaunszene/README.md) |

Die vielen anderen Branches auf GitHub sind älter als diese Arbeit. Sie sind weder übernommen noch gelöscht.

## Ziel

Alte Schwarz-Weiß-Filme für die gewerbliche Nutzung restaurieren und einfärben. Alles läuft über die Oberfläche, jede Szene
lässt sich einzeln nachbessern, und die Farben bleiben über den ganzen Film gleich (Farb-Bibel).

## Was fertig ist

- **Film einlesen:** Halbbilder, 3:2-Pulldown, doppelte Bilder in Stummfilmen, gestauchte Bilder und schwankende Bildraten
  werden erkannt und bereinigt. Filme in Spielfilmlänge laufen durch.
- **Zustand beurteilen:** Jede Szene wird gemessen, und das Programm schlägt Einstellungen vor. Jeder Reparaturschritt ist pro
  Szene einstellbar.
- **Restaurieren:** Bildstand, Flackern, Rauschen, Staub und Kratzer. Staub findet ein eigenes kleines Netz
  ([`dust-judge.md`](dust-judge.md)). Buchstaben auf Texttafeln bleiben heil.
- **Einfärben:** DDColor färbt Einzelbilder, die Farbe wandert entlang der Bewegung durch die Szene. Texttafeln und
  einzeln gezeigte Briefe bleiben schwarz-weiß.
- **Farb-Bibel:** Dinge werden automatisch gesucht (Florence-2) und mit Farbvorschlägen eingetragen. „Dasselbe wie“ verbindet
  Einträge mit einem Klick. Neu eingefärbt wird nur, was sich geändert hat.
- **Gleiche Dinge, gleiche Farbe (neu):** DINOv2 erkennt Zaun, Wand oder Kleid auch aus einer anderen Kameraposition. Die
  Szenen einigen sich auf die Farbe, die die meisten haben (`scripts/agree_stills.py`).
- **Ausgabe:** 10 Bit und ProRes, richtige Farbkennzeichnung, Untertitel, eigene Tonspur.
- **Oberfläche:** auf Deutsch, in fünf Gruppen, mit einem grünen Knopf für den nächsten Schritt; auch auf dem Handy bedienbar.
- **Lizenzen:** Ein Schalter lässt nur Modelle zu, die gewerblich erlaubt sind
  ([`commercial-model-guard.md`](commercial-model-guard.md), [`model-license-audit.md`](model-license-audit.md)).

## Nur auf dem Windows-PC, noch nicht gesichert

Bis das hier auf GitHub oder in einer Sicherungskopie liegt, im Projektordner auf dem PC nichts löschen, aufräumen oder aktualisieren.
Vor allem kein `git clean`: Es würde die drei Werkzeug-Ordner löschen.

- **Szenen-Zeitleiste:** Branch `feat/shot-timeline-workbench`, laut [#42](https://github.com/DennLie/ai-remaster-pipeline/issues/42)
  die Commits `022645e` bis `502618b`. Die Aufgaben #42 bis #48 sind als erledigt geschlossen, der Code war aber nie auf GitHub
  (zuletzt geprüft am 25. Dezember 2026). [#49](https://github.com/DennLie/ai-remaster-pipeline/issues/49) bis
  [#52](https://github.com/DennLie/ai-remaster-pipeline/issues/52) sind offen und bauen darauf auf.
- **Vor dem Übernehmen vergleichen:** Seitdem sind eine Szenenliste und Einstellungen pro Szene auf anderem Weg entstanden. Beides
  überschneidet sich mit der Zeitleiste. Erst sichern, dann entscheiden, was davon noch gebraucht wird.
- **Weitere Staub-Detektoren:** eigener Code in `tools/bopb`, `tools/anomalib` und `tools/neural_defects`. `.gitignore` schließt die Ordner
  aus, deshalb lädt ein `git push` sie nicht mit hoch. Ob es eine Sicherungskopie gibt, ist nicht bekannt.

## Was offen ist

1. **Noch nie auf einer Grafikkarte gelaufen.** Alles wurde auf dem Prozessor eines Cloud-Rechners und in den Prüfungen auf GitHub
   getestet. Verbreitern, Hochskalieren und Dearchive über ComfyUI sind gar nicht mit echten Modellen getestet, ebenso SAM 2.1.
2. **Geschwindigkeit der Restaurierung.** Die Reparaturschritte rechnen nur auf dem Prozessor. Am längsten dauert Staub.
3. **Busters Weste** und andere sehr dunkle Dinge schwanken noch etwas in der Farbe (2,5, vorher 4,6). Ganz gleich werden sie nur mit
   einem Eintrag in der Farb-Bibel.
4. **Pflanzen werden durch das Angleichen brauner.** In der Zaunszene bleibt weniger als die Hälfte des Grüns. Das meiste davon war ein
   Grünstich über einem ganzen Bild. Meist färbt schon das Farbmodell Pflanzen braun; Einigen allein kann kein Grün hinzufügen.
5. **Einzelne falsche Farben in *Neighbors*:** eine gelbliche Hauswand in Szene 19, eine unscharfe bläuliche Frau in Szene 29.
   Der Rasen im Stadion ist zu rötlich.
6. **Farb-Bibel-Suche:** ARP liest jetzt selbst aus den Bildern, was in einem Film vorkommt (`ai_remaster_gui/things_in_film.py`). Offen:
   Ohne SAM 2.1 dauert das auf dem Prozessor lange, und auf einem ganzen Film ist es noch nicht gelaufen.
7. **Ein von Hand verbessertes Farbbild** überträgt sich nur auf Bilder desselben Ausschnitts. Für andere Kamerapositionen ist die
   Farb-Bibel der Weg: Sie bietet bei „Dasselbe wie“ jetzt zuerst Dinge derselben Art an, und mit den Umrissen bekommt immer das
   ganze Ding die Farbe.
8. **Abgleich der Farbbilder** (`scripts/match_stills.py`) ist auf dem Prozessor langsam, wird aber noch gebraucht: Dieselbe Stelle in zwei
   Bildern liegt danach 0,4 statt 1,3 auseinander, und *Tears of Steel* kommt den echten Farben etwas näher. Dafür steigt der Abstand
   der markierten Dinge leicht (1,08 auf 1,16), und die Pflanzen verlieren Grün (0,13 auf 0,09).
9. ***Robinson Crusoe*:** In der Sturmszene bleiben Kratzer übrig, vor allem auf stark zerriebenem Film.
10. **Dinge, die nur in einem einzigen Bild zu sehen sind** (ein Stock, eine Radspeiche), kann die Staubsuche für Schmutz halten.
11. **Texttafeln mit nur ein oder zwei kurzen Wörtern** werden jetzt meist erkannt: 909 statt 120 von 1040 nachgebauten Tafeln.
    In 72 echten Filmen von 1905 bis 1929 kamen 85 Tafeln dazu und kein Fehlalarm. Einige Dutzend werden dort
    weiter übersehen: Tafeln mit breitem hellem Rahmen, mit Zeichnungen oder mit Schrift am Rand, dazu sehr blasse.
12. **Lizenz:** Die Bedingungen für Gemma (Teil von LTX 2.3) konnten nur in einer Kopie gelesen werden. Die Lizenz der
    Dearchive-LoRA ist ungeklärt.
13. **Linux:** Es gibt kein Installationsprogramm, nur `launch_gui.sh` und `scripts/bootstrap_runpod.sh` als Vorlage.

## Was nicht funktioniert hat

- **Gleiche Dinge an den Merkmalen von DDColor erkennen:** Unter den ähnlichsten Stellen war nur in 58 % der Fälle dasselbe Ding,
  und die Pflanzen wurden braun. DINOv2 small schafft 78 %; das größere DINOv2 base war nicht besser.
- **Viele Szenen zusammen als ein großes Bild einfärben:** half nur teilweise.
- **Der alte Abgleich allein** (nur derselbe Ausschnitt): senkt den Farbabstand in der Zaunszene nur von 5,0 auf etwa 4,7.
- **Kleidung derselben Person automatisch über Szenen hinweg erkennen:** nur 54 bis 59 % richtig, deshalb nicht eingebaut. Das war
  vor DINOv2; ein neuer Versuch damit steht aus.
- **Die Farben eines verbesserten Bildes mit DINOv2 direkt auf andere Kamerapositionen übertragen:** Je Bildstelle kamen in der
  Zaunszene 56 % der Änderung an, der Zaun wurde fleckig. Je zusammenhängender Fläche waren es 67 %, aber ein Zaun hinter einer Person
  blieb auf einer Seite in der alten Farbe. Dinge, die im verbesserten Bild fehlten, änderten sich dabei um rund 6 %.
- **Das Staubnetz auf zerriebenem Film weiter trainieren:** fand dreieinhalbmal so viele Schäden, löschte aber in *Neighbors* eine
  Hand und einen Arm. Zurückgenommen. Eine fehlende Hand ist schlimmer als ein Kratzer.
- **Grüne Bilder in *Robinson Crusoe*:** Zuerst wurde fälschlich AV1 verdächtigt. Schuld war der Rauschfilter bei Schwarz-Weiß-Filmen;
  das ist behoben. Prüfungen, die nur Helligkeit und Durchschnitt ansehen, bemerken so etwas nicht.
- **`bm3d` und `ffmpeg_median`:** brachten in den Messungen nichts und werden nicht mehr angeboten.

## Wichtigste Messwerte

**Farbgleichheit in der Zaunszene** (kleiner ist besser):

| Ding | Farbmodell allein | nach dem Einigen (DINOv2) | ganzes Programm | ganzes Programm vorher |
|---|---|---|---|---|
| Zaun, seine Seite | 2,8 | 0,6 | 0,8 | 0,8 |
| Zaun, ihre Seite | 5,8 | 0,5 | 0,9 | 3,5 |
| verputztes Haus | 5,2 | 0,8 | 1,0 | 0,9 |
| Ziegelwand | 4,7 | 1,0 | 1,1 | 1,4 |
| Kleid der jungen Frau | 2,5 | 0,2 | 0,2 | 0,8 |
| Weste von Buster | 5,7 | 2,8 | 2,5 | 4,6 |
| Rock der Mutter | 5,0 | 0,7 | 0,9 | 0,6 |
| Weste des Vaters | 7,1 | 2,4 | 2,1 | 4,7 |
| Hemd des großen Mannes | 2,7 | 0,7 | 0,7 | 0,7 |
| **alle zusammen** | **4,61** | **1,08** | **1,16** | **2,01** |

Anteil Grün in den Pflanzen: 0,22 / 0,13 / 0,09 / 0,09. Rund drei Viertel des Verlusts kommen aus Szene 23: Dort färbt das
Farbmodell das ganze Bild grünlich, auch die Hauswand. Ohne sie sind es 0,14 / 0,10 / 0,10 / 0,11.

In der letzten Spalte steht das ganze Programm, bevor Unterschiede im Dunkeln weniger zählten. Die Zahlen für Busters Weste sind
nicht mit älteren vergleichbar (8,0 / 6,6 / 6,8): In Szene 5 lag die Markierung zum großen Teil auf dem Hemd.

Alle 115 Bilder mit dem ganzen Programm einzufärben dauerte auf zwei bis vier Prozessorkernen rund 30 Minuten.

Gegenprobe mit einem Film, dessen echte Farben bekannt sind (*Tears of Steel*): Der Abstand zu den echten Farben sank leicht von
15,22 auf 14,87. Das Angleichen macht die Farben also nicht falscher.
Neue Messung mit 143 Bildern, seit Unterschiede im Dunkeln weniger zählen: 16,95 vor dem Einigen, 16,58 mit dem alten und 16,31 mit
dem neuen Einigen. Echtes Grün blieb zu 34 / 37 / 34 % grün.

Gegenprobe mit 230 anderen Bildern aus *Neighbors*: Dieselbe Stelle in zwei Bildern lag 3,62 auseinander, nach dem alten Einigen 1,60,
nach dem neuen 1,54.

**Zeit der Restaurierung** (4 Prozessorkerne mit 2,1 GHz, 120 Bilder in Full HD, ohne Grafikkarte):

| Schritt | je Bild | *Neighbors* ganz (27.036 Bilder) |
|---|---|---|
| Staub und Kratzer | 0,56 s | 4,2 Stunden |
| Bildstand | 0,38 s | 2,9 Stunden |
| Flackern | 0,13 s | 1,0 Stunden |
| Rauschen | 0,10 s | 0,8 Stunden |

Staub nutzt dabei im Schnitt 3,2 von 4 Kernen und rund 2 GB Arbeitsspeicher.

**Staub:** Auf künstlich beschädigtem Film verschwinden 84 bis 94 % der Schäden, vorher waren es 73 bis 84 %
([`dust-judge.md`](dust-judge.md)). **Rauschen und Flackern:** [`noise-and-flicker-measured.md`](noise-and-flicker-measured.md).
**Arbeitsdateien:** AV1 schreibt etwa doppelt so schnell wie VP9 und bleibt näher am Film
([`working-files-measured.md`](working-files-measured.md)).

## Modelle

Modelle liegen nicht im Repository. Das Programm lädt sie beim ersten Gebrauch.

| Modell | wofür | Größe | Lizenz |
|---|---|---|---|
| [DDColor](https://huggingface.co/piddnad/ddcolor_modelscope) | Einzelbilder einfärben | 0,91 GB | Apache-2.0 |
| [DINOv2 small](https://huggingface.co/facebook/dinov2-small) | gleiche Dinge erkennen | 0,09 GB | Apache-2.0 |
| [Florence-2 large](https://huggingface.co/florence-community/Florence-2-large) | Dinge für die Farb-Bibel finden | 1,55 GB | MIT |
| [SAM 2.1 large](https://huggingface.co/facebook/sam2.1-hiera-large) | Umrisse | 0,90 GB | Apache-2.0 |
| [FlashVSR 1.1](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1) | Hochskalieren | 6,95 GB | Apache-2.0 |
| [SeedVR2 3B](https://huggingface.co/numz/SeedVR2_comfyUI) | Hochskalieren | 3,89 GB | Apache-2.0 |
| LTX 2.3 mit Zubehör | Verbreitern, Dearchive | rund 65 GB | LTX-Lizenz mit Bedingungen, bis zur Bestätigung gesperrt |

Grafikspeicher wurde nie gemessen. DDColor braucht rechnerisch 0,9 GB für das Modell und 0,7 GB für ein Bild; für LTX nennt das
Projekt mindestens 16 GB und empfiehlt 24 GB.

## Testfilme

Filme liegen nicht im Repository.

- [*Neighbors* (1920)](https://archive.org/download/neighbors-1920/Neighbors%20%281920%29%20.mkv), Full HD, 838 MB. Die Zaunszene liegt
  zwischen Sekunde 28,5 und 134,5. **Achtung:** Laut Dateititel stammt die Kopie von einer Blu-ray. Der Film ist alt, aber an einer
  neu restaurierten Fassung können eigene Rechte bestehen. Zum Testen reicht sie; vor einer Veröffentlichung muss die Herkunft
  geklärt oder eine andere Kopie genommen werden.
- [*Robinson Crusoe*](https://huggingface.co/datasets/davanstrien/prelinger-archives-open/resolve/main/data/RobinsonCrus.mp4), 640 x 480,
  79 MB, eine stark abgenutzte Kopie aus dem Prelinger-Archiv. Am selben Ort liegen `FarmerMi1920.mp4`, `Kinogram1924.mp4`,
  `StuntCom1918.mp4` und `TribuneA1924.mp4`.
- [*Tears of Steel*](https://storage.googleapis.com/shaka-demo-assets/tos/video_480p_1M.mp4), 480p, 92 MB, (CC) Blender Foundation,
  CC BY 3.0: ein sauberer Farbfilm als bekannte Lösung für Messungen.

## Wünsche und Entscheidungen des Auftraggebers

- Nur Modelle, die für gewerbliche Nutzung erlaubt sind. Hochskalieren mit FlashVSR und SeedVR2 ist freigegeben.
- Eine allgemeine Lösung für beliebige alte Filme, nicht auf einen Film zugeschnitten.
- *Robinson Crusoe* sagt mehr über die Restaurierung aus als *Neighbors*, weil *Neighbors* schon restauriert war.
- Staub und Kratzer waren auf beiden Filmen anfangs deutlich zu schwach erkannt. Das soll so gut wie möglich werden.
- Hauptaufgabe zuletzt: das automatische Befüllen der Farb-Bibel und das Einfärben testen und verbessern. Aufgefallen sind ungleiche
  Farben bei Zaun, Hauswänden, Ziegeln, dem Kleid der Frau und Busters Weste.
- Einstellungen sollen pro Szene möglich sein.
- Getestet werden soll künftig auf einem eigenen Rechner mit Grafikkarte, neben dem vorhandenen ComfyUI. Der Plan dafür ist
  freigegeben, das vorhandene ComfyUI wird nicht verändert. Ob die Einrichtung schon begonnen hat, ist hier nicht bekannt.
- Fertiges sollte bisher von selbst in `main` kommen, sobald alle Prüfungen auf GitHub bestanden sind. Für die Übergabe gilt:
  nichts zusammenführen und nichts löschen. Das neue Projekt fragt am besten nach, wie es weitergehen soll.
- Antworten auf Deutsch, kurz und ohne Fachsprache. In der Oberfläche gilt „du“.
- Mehrere Agenten dürfen gleichzeitig arbeiten, wo es sinnvoll ist.

## Tests starten

Einmal einrichten (Python 3.13, dazu `ffmpeg` und für die Oberfläche Node.js 22):

```bash
python3.13 -m venv .venv
```

```bash
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

```bash
.venv/bin/pip install -r requirements.txt huggingface_hub httpx safetensors matplotlib pytest pytest-timeout
```

Ohne Grafikkarte steht am Ende der zweiten Zeile `cpu` statt `cu130`. Mit Grafikkarte unter Linux wurde diese Einrichtung noch nicht
ausprobiert. Klemmt sie, steht in `.github/workflows/tests.yml` die Zusammenstellung, mit der die Prüfungen auf GitHub laufen.
Alle Tests, etwa 7 Minuten auf vier Kernen:

```bash
benchmarks/messwerkzeuge/alle_tests.sh .venv/bin/python
```

Ein einzelner Bereich, hier das Angleichen der Farben:

```bash
.venv/bin/python -m pytest -q tests/test_agree_stills.py tests/test_match_stills.py
```

Auf GitHub laufen bei jedem Hochladen dieselben Tests unter Windows und Linux sowie die der Oberfläche (rund 30 Minuten). Ein neues
Hochladen bricht einen laufenden Durchgang ab.

**Zeiten auf einem Rechner messen**, mit 5 Sekunden Film in Full HD:

```bash
ffmpeg -ss 60 -i Neighbors.mkv -t 5 -an -c:v ffv1 probe.mkv
```

```bash
.venv/bin/python benchmarks/messwerkzeuge/zeiten.py probe.mkv
```

**Farbgleichheit messen:** drei Befehle in [`benchmarks/zaunszene/README.md`](../benchmarks/zaunszene/README.md).

**Erster Test auf der Grafikkarte:** ein Bild einfärben. Danach zeigt sich, ob CUDA wirklich benutzt wird.

```bash
ffmpeg -ss 2 -i probe.mkv -frames:v 1 bild.png
```

```bash
.venv/bin/python scripts/ddcolor_reference.py --input-image bild.png --output bild_farbe.png --auto-download --device cuda
```

## Nicht gesichert

Auf dem Cloud-Rechner bleiben zurück und gehen mit ihm verloren: Filme und Ausschnitte, geladene Modelle, eingefärbte Probebilder und
Vergleichsvideos. Alles davon lässt sich mit den Links und Befehlen oben neu erzeugen, die gezeigten Vergleichsbilder nur ungefähr.
