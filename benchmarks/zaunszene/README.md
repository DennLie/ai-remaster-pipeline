# Zaunszene: bekommt dasselbe Ding in jeder Szene dieselbe Farbe?

Die Anfangsszene von *Neighbors* (1920) zeigt in 33 Einstellungen immer wieder denselben Zaun, dieselben Häuser und
dieselben Kleider. In 31 davon sind neun Dinge und dazu Pflanzen von Hand markiert.

- `stellen.json`: die Markierungen
- `bilder.csv`: welches Bild des Films zu welcher Einstellung gehört. Gezählt ab 0, 24 Bilder in der Sekunde;
  `hauptbild` 1 sind die markierten Bilder
- `messen.py`: holt die Bilder aus dem Film und misst das Ergebnis

Der Film liegt nicht hier: [Neighbors, Full HD, 838 MB](https://archive.org/download/neighbors-1920/Neighbors%20%281920%29%20.mkv)
(MD5 `029732f7de9af59a46d70c4f99cc9be7`). Die kleinere MP4 am selben Ort hat nur 854 x 480 Punkte und gibt andere Zahlen.

```bash
python benchmarks/zaunszene/messen.py bilder Neighbors.mkv /tmp/zaun
```

```bash
python scripts/ddcolor_reference.py --manifest /tmp/zaun/szenen.csv --output-root /tmp/zaun/farbe --auto-download --no-further-stills
```

```bash
python benchmarks/zaunszene/messen.py farben /tmp/zaun/farbe
```

Mit `--no-match-stills` beim zweiten Befehl kommt heraus, was das Farbmodell allein rät. Vor einem zweiten Durchgang den
ersten Befehl wiederholen, weil der zweite die Szenenliste fortschreibt.

## Ergebnis

Mittlerer Abstand der Farben desselben Dings (CIE Lab, auf gleiches Licht umgerechnet; kleiner ist besser):

| Ding | Farbmodell allein | nach dem Einigen (DINOv2) | ganzes Programm |
|---|---|---|---|
| Zaun, seine Seite | 2,8 | 0,5 | 0,8 |
| Zaun, ihre Seite | 5,8 | 2,9 | 3,5 |
| verputztes Haus | 5,2 | 0,7 | 0,9 |
| Ziegelwand | 4,7 | 1,1 | 1,4 |
| Kleid der jungen Frau | 2,5 | 0,4 | 0,6 |
| Weste von Buster | 8,0 | 6,6 | 6,8 |
| Rock der Mutter | 5,0 | 0,3 | 0,6 |
| Weste des Vaters | 7,1 | 5,1 | 4,8 |
| Hemd des großen Mannes | 2,7 | 0,7 | 0,7 |
| **alle zusammen** | **4,87** | **2,05** | **2,24** |

Anteil Grün in den Pflanzen: 0,22 / 0,10 / 0,09. Die Pflanzen verlieren also etwa die
Hälfte ihres Grüns.
