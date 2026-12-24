# Avatar Artificial Clip Generator

Lokaler Generator für sprechende Bilder (Talking Head mit Lippensynchronisation). Alles läuft lokal.
Ziel-Hardware: RTX 4070 Super (12 GB VRAM), 32 GB RAM, Pop!_OS.

**Stand: Etappe 3 (Gradio-Oberfläche).** Wan 2.2 S2V wurde auf einer RTX 4070 SUPER getestet (Vorschau, 5 s und 8 s Clips); die Oberfläche selbst ist bisher nur mit Mock-Engines getestet.

## Installation (Etappe 1)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
sudo apt install ffmpeg
```

## Stimmen

```bash
python scripts/download_piper_voices.py          # zeigt Liste und Größe (ca. 455 MB gesamt)
python scripts/download_piper_voices.py --yes    # lädt alle nach voices/piper/
python scripts/download_piper_voices.py de_DE-thorsten-high --yes   # nur eine
```

Stimmen liegen unter `voices/<engine>/` und werden automatisch erkannt (Piper-Lizenzen je Stimme prüfen).

## Probehören

```bash
python scripts/preview_audio.py --list
python scripts/preview_audio.py "Hallo, ich bin dein Avatar." --voice piper/de_DE-thorsten-high \
    --speed 1.0 --pause 0.3 --effect robot
```

Effekte: `none`, `robot`, `radio`, `reverb`. Audio über 10 s wird abgelehnt (`config.yaml`).

## Video (Etappe 2)

```bash
scripts/install_comfyui.sh                 # ComfyUI + PyTorch (CUDA) in ComfyUI/.venv, ca. 3-4 GB
python scripts/download_models.py          # zeigt Modelle, Größe, Lizenz (ca. 23,6 GB gesamt)
python scripts/download_models.py --yes
scripts/start_comfyui.sh                   # in eigenem Terminal
python scripts/run_wan_s2v.py bild.png --text "Hallo!" --voice piper/de_DE-thorsten-high --quality preview
```

Stufen (`config.yaml`, `video.quality`): preview (2 s, 4 Schritte, Lightning-LoRA), fast, normal, high (20 Schritte ohne LoRA).
Das Ergebnis landet in `outputs/<Datum_Uhrzeit>/` (video.mp4, audio.wav, Eingabebild, settings.json).

Technik: Wan 2.2 S2V arbeitet mit 16 fps; ein Chunk liefert ca. 80 Frames (5 s), längere Clips werden über
`WanSoundImageToVideoExtend` verkettet (wie in der offiziellen ComfyUI-Vorlage). Standardmodell ist fp8_scaled
(15,3 GB); ComfyUI lagert auf 12 GB VRAM automatisch in den RAM aus. GGUF ist über `engines.wan_s2v.unet_loader: gguf`
und `WITH_GGUF=1 scripts/install_comfyui.sh` vorgesehen.

## Bedienung (Oberfläche)

```bash
scripts/start.sh        # startet ComfyUI (falls nicht schon aktiv) und die App auf http://127.0.0.1:7860
```

- Die Oberfläche ist kompakt für ein Fenster von ca. 600x400 Pixeln gebaut: Tabs „Erstellen / Ergebnis / Verlauf", seltene Einstellungen im Klappmenü „Mehr"; nach dem Erzeugen springt die App zum Ergebnis.
- **Erstellen:** Bild hochladen (die Auflösung wird nach dem Seitenverhältnis vorgeschlagen), Text eingeben, Bewegungs-Vorlage
  oder eigenen Prompt, Stimme/Tempo/Pause/Effekt wählen, mit „Probehören" Stimme und Länge prüfen, dann „Video erzeugen".
- Die Qualitätsstufe steuert Schritte und Lightning-LoRA; „Vorschau" kürzt das Audio auf 2 s.
- Es läuft immer nur ein Job; weitere warten in der Warteschlange. „Abbrechen" stoppt den laufenden Job.
- **Liste:** mehrere Clips am Stück. Pro Zeile Zieldateiname und Text (oder viele Zeilen auf einmal im Format `name | text`
  einfügen). Es gelten die Einstellungen aus „Erstellen“ (Bild, Stimme, Auflösung, Stufe, Bildrate). Ablauf: zuerst wird
  die Sprache aller Texte vorbereitet (CPU), dann Video für Video erzeugt; die Modelle bleiben dabei geladen und werden erst
  nach der ganzen Liste freigegeben. Ein Fehler (z. B. Text zu lang, Speicher voll) stoppt die Liste nicht. Ergebnis:
  `outputs/<Datum_Uhrzeit>_<name>/<name>.mp4`.
- **Bildrate:** 16 fps ist nativ (Standard). 24 fps wird per ffmpeg aus den 16 fps berechnet (CPU, nach dem Modell; Länge und
  Lippensync bleiben gleich; bei schnellen Mundbewegungen können leichte Schlieren entstehen). Gemessen auf einer langsamen
  4-Kern-Testmaschine: ca. 28 s für 10 s Video in 480p, ca. 70 s in 720p.
- **Profil (Combobox ganz oben):** „Individuell“ lässt alle Einstellungen frei. „Avatar Mondschürfer“ erzeugt das
  Spielformat (pl_mpeg): `.mpg` (MPEG-1 Programmstream), 480×480, 30 fps, MP2 32 kHz mono, höchstens 10 s. Das Profil
  sperrt Auflösung und Bildrate, verlangt eine Clip-ID (= Dateiname, z. B. `clip_capsules_start`, nur a-z, 0-9, `_`, `-`) und
  legt die `.mpg` im Zielordner ab (`profiles.mondschuerfer.export_dir` in `config.yaml`, in der App im Klappmenü
  änderbar; später auf `assets/clips/` des Spiels stellen). Vorhandene Clips werden nur mit der Option „Vorhandene Clips
  überschreiben“ ersetzt. In der Liste ist die Spalte „Dateiname“ die Clip-ID. Zusätzlich bleibt im Ergebnisordner
  (`outputs/…`) die MP4-Fassung zur Ansicht. Die Qualität (`video_qscale: 3`) und die Audiobitrate (96 kbit/s) sind
  Startwerte, weil die Bitrate im Spiel nicht festgelegt war.
- **Profil „Komödie“:** Dialog zweier Figuren. Je ein Bild für Sprecher 1 und Sprecher 2, je eine Stimme (auch zwei
  geklonte Chatterbox-Stimmen). Der Dialog steht in einer Tabelle mit den Spalten „Sprecher“ (1 oder 2) und „Text“; Zeilen
  per „＋ Sprecher 1“ / „＋ Sprecher 2“ anhängen oder im Klappfeld mehrere Zeilen im Format `1: Text` einfügen. Unter der
  Tabelle steht die geschätzte Länge je Zeile (max. 10 s je Zeile). Ablauf wie beim Nachrichtensprecher: erst die Sprache
  aller Zeilen, dann je Zeile ein Video mit Bild und Stimme des Sprechers (gleicher Seed), am Ende Schnitt (hart oder
  Überblendung), 0,3 s Pause nach jeder Zeile (`profiles.komoedie.line_pause`).
  - **Darstellung „Schnitt (2 Bilder)“:** je Zeile das Bild des Sprechers (Wan 2.2 S2V), Schnitt und Gegenschuss.
  - **Darstellung „Gemeinsames Bild“:** ein Bild mit beiden Figuren (InfiniteTalk, offizielle ComfyUI-Vorlage
    `video_wan2_1_infinitetalk`, Modus „zwei Sprecher“). „Sprecher 1 steht links/rechts“ legt fest, welche Bildhälfte
    zu Sprecher 1 gehört. Das Video entsteht in Abschnitten von höchstens 81 Bildern (25 fps), geschnitten an den
    Sprecherwechseln, sodass immer genau eine Figur spricht und die andere still bleibt. Höchstens 480p und 90 s
    (`profiles.komoedie.shared_max_seconds`). Modelle (ca. 22,7 GB, Text-Encoder und VAE sind schon da):
    `python scripts/download_models.py --set dialog --yes`. Braucht ein aktuelles ComfyUI (Node
    `WanInfiniteTalkToVideo`): `scripts/update_comfyui.sh` (aktualisiert Code und Pakete in `ComfyUI/.venv`,
    startet den Dienst neu; nie das System-pip verwenden).
- **Profil „Nachrichtensprecher“:** für längere Texte. Absätze werden durch eine Leerzeile getrennt; unter dem Textfeld
  steht für jeden Absatz die geschätzte Länge und wie viel Zeit bis zur Grenze von 10 s bleibt („Probehören“ misst genau).
  Ablauf: erst wird die Sprache aller Absätze erzeugt (ein zu langer Absatz bricht vor dem ersten Video ab), dann je
  Absatz ein Video mit demselben Bild und Seed (Modelle bleiben geladen), am Ende werden alle Teile zusammengeschnitten
  (harter Schnitt oder Überblendung, im Klappmenü „Mehr“). Nach jedem Absatz außer dem letzten folgen 0,4 s Stille.
  Die Tabs „Video→Video“ und „Liste“ sind in diesem Profil ausgeblendet. Ergebnis: `<Dateiname>.mp4` plus die Einzelteile
  `teil_01.mp4 …` im Ergebnisordner. Einstellungen in `config.yaml` unter `profiles.nachrichtensprecher`.
  Grenze: Jeder Teil beginnt wieder beim Ausgangsbild; an den Schnitten kann die Kopfhaltung springen.
- **Vorlauf und Sprechpausen:** Vor dem Sprechen bleibt die Figur standardmäßig 1 s stumm im Bild (Regler „Vorlauf“ im
  Klappmenü „Mehr“, 0–3 s; `tts.lead_in` in `config.yaml`; im Nachrichtensprecher nur vor dem ersten Absatz). Pausen im
  Text: `[pause 1s]`, `[pause 0,5s]` oder `[pause 500ms]` (höchstens 5 s je Pause, für Piper und Chatterbox). Vorlauf und
  Pausen zählen zur 10-s-Grenze; der Zeichenzähler rechnet sie mit ein.
- **Letzte Einstellungen:** Bei „Probehören“, „Erzeugen“ und „Liste starten“ merkt sich die App die verwendeten
  Einstellungen (Profil, Bild, Text, Stimme, Regler, Auflösung, Qualität, Bildrate, Seed, Übergang, Dateiname/Clip-ID,
  Zielordner, Bewegung) in `.work/last_settings.json` und setzt sie beim nächsten Start wieder ein. Nicht mehr vorhandene
  Werte (z. B. eine gelöschte Stimme) fallen auf den Standard zurück. Datei löschen = Werkseinstellungen.
- **Bewegungs-Vorlagen:** Mit „＋“ eine eigene Vorlage anlegen: Titel und Beschreibung auf Deutsch eingeben,
  „Übersetzen“ zeigt darunter den englischen Prompt (anpassbar), „Vorlage speichern“ nimmt sie in die Auswahl auf.
  Bei Auswahl wird der englische Prompt ins Prompt-Feld übernommen; eigene Vorlagen lassen sich mit 🗑 löschen.
  Gespeichert in `data/bewegungsvorlagen.json` (nicht im Repo). Die Übersetzung läuft lokal auf der CPU (Argos-Translate-
  Modell Deutsch→Englisch über CTranslate2, ca. 150 MB, kein PyTorch nötig):
  `python scripts/download_translator.py` (zeigt die Größe), `… --yes` (lädt). Lehnt der Server den direkten Download ab,
  die Datei im Browser laden und mit `python scripts/download_translator.py --file <Datei>` installieren.
- **Laufzeit und Restzeit:** Beim Generieren zeigt die Statuszeile „Laufzeit · Rest ca.“. Die Restzeit ergibt sich aus
  dem Tempo der Rechenschritte (Ladezeiten der Modelle zählen nicht mit); vor dem ersten Schritt aus früheren Läufen
  mit gleicher Qualität und Auflösung, hochgerechnet auf die Textlänge. Im Nachrichtensprecher steht je Absatz die
  Rechenzeit. Der Verlauf zeigt die Dauer jedes Laufs (ältere Einträge ohne Angabe: „–“).
- **Verlauf:** bisherige Clips mit ihren Einstellungen (`outputs/<Datum_Uhrzeit>/`).
- Fehlt Auslagerungsspeicher (Swap < 8 GB bei < 48 GB RAM), zeigt die App einen Hinweis.

## Bessere Stimmen: Chatterbox Multilingual (optional, GPU)

[Chatterbox](https://github.com/resemble-ai/chatterbox) (Resemble AI, MIT-Lizenz), Modell **Multilingual V3**, klingt
deutlich natürlicher als Piper und klont eine Stimme aus 5–15 s Referenz-Audio. Es läuft auf der GPU in einer eigenen
Umgebung (`.venv-chatterbox`, weil Chatterbox feste Versionen von torch/numpy verlangt) als Hilfsprozess. Der Prozess
bleibt fürs Probehören geladen und wird vor jedem Video beendet, damit ComfyUI den Grafikspeicher bekommt.

```bash
scripts/install_chatterbox.sh            # eigene Umgebung + PyTorch (CUDA), grob 3-4 GB
scripts/download_chatterbox.sh           # zeigt Modelldateien und Größe
scripts/download_chatterbox.sh --yes     # lädt nach models/chatterbox
```

- Stimmen: `voices/chatterbox/*.wav` (eine Referenzaufnahme je Stimme) plus eine eingebaute Standardstimme (englischer
  Sprecher). Neue Stimmen in der App unter „Mehr → Neue Stimme aus Referenz-Audio“ (Upload oder Mikrofon, wird auf 15 s
  gekürzt). Tipp: saubere Aufnahme ohne Musik/Hall, in der Sprache des Textes (Deutsch).
- Regler (erscheinen bei Chatterbox-Stimmen): **Ausdruck** (exaggeration, Standard 0,5; höher = emotionaler und etwas
  schneller) und **Stimmführung** (cfg_weight, Standard 0,5; ca. 0,3 = ruhiger/langsamer). Tempo wird per ffmpeg (atempo)
  angepasst, die Satzpausen wie bei Piper.
- Chatterbox versieht jede Ausgabe mit einem unhörbaren Wasserzeichen (Resemble Perth).

## Video → Video (Profil „Entwurfs Video zu Video“)

Im Profil „Entwurfs Video zu Video“ (Combobox ganz oben) zeigt die App nur diese Bedienung (Tabs „Erstellen“ und
„Liste“ sind dort ausgeblendet). Ein vorhandener Clip (Spielaufnahme, Mock-Render) gibt Bewegung und Aufbau vor,
der Prompt bestimmt Inhalt und Aussehen.
Modell: **Wan 2.2 Fun Control 5B** (offizielle ComfyUI-Vorlage `video_wan2_2_5B_fun_control`), 24 fps, höchstens 5 s
(121 Bilder); längere Clips werden gekürzt, der Clip wird füllend auf die Zielgröße skaliert und mittig beschnitten.

- **Steuerung:** „Kanten“ berechnet Canny-Kanten aus dem Clip (gut für Spielaufnahmen). „Direkt“ verwendet den Clip
  unverändert als Steuervideo, z. B. einen Tiefen-, Kanten- oder Posen-Render aus Blender.
- **Stil:** Fotorealistisch, Comic, 3D-Animation oder ohne Zusatz (Prompt-Zusätze in `config.yaml` unter `v2v.styles`).
- **Referenzbild (optional):** gibt Aussehen/Charakter vor.
- **Auflösung:** 832×480 (empfohlen), 960×544, 1280×704 (Maximum des Modells, langsam), 704×704, 480×832.
- **Qualität:** Vorschau 10 / Normal 20 / Hoch 30 Schritte (Startwerte).
- Der Ton des Eingabe-Clips wird auf Wunsch übernommen. Ergebnis in `outputs/<Datum_Uhrzeit>_<name>/` mit `input.mp4`.

Modelle: `python scripts/download_models.py --set v2v` (Fun-Control-5B 9,3 GB, Wan-2.2-VAE 1,3 GB; der Text-Encoder
ist schon von Wan 2.2 S2V da). ComfyUI weist selbst darauf hin, dass das 5B-Modell oft keine sehr guten Ergebnisse liefert.

## Fernbetrieb (Heimnetz und WireGuard)

Die App läuft dauerhaft im Hintergrund und ist im Heimnetz erreichbar, also auch per WireGuard von unterwegs.
ComfyUI bleibt nur lokal erreichbar (127.0.0.1).

```bash
scripts/set_password.sh                 # Benutzername + Passwort (nur Prüfsumme in ~/.config/avatargen/login.json)
scripts/install_services.sh             # Dienste einrichten und starten
sudo loginctl enable-linger "$USER"     # einmalig: Dienste laufen ohne Anmeldung und nach einem Neustart
```

Danach: `http://<IP-des-Rechners>:7860` im Browser (Login). Das Desktop-Icon hängt sich an den laufenden Dienst.
`scripts/start.sh` dann nicht zusätzlich starten (Port belegt).

- **Dienste** (systemd, Benutzerebene): `avatargen-comfyui`, `avatargen-app` starten nach einem Absturz automatisch neu.
- **Wächter** (`avatargen-watchdog.timer`, jede Minute): Antworten App oder ComfyUI dreimal in Folge nicht (je 20 s
  Wartezeit), wird der Dienst neu gestartet; danach 3 min Schonfrist. Protokoll: `.work/watchdog.log`.
  Einstellungen in `config.yaml` unter `server.watchdog`.
- **Tab „System“:** VRAM-Belegung und Prozesse (auch anderer Anwendungen, nur Anzeige), „VRAM freigeben“ (entlädt die
  Modelle dieser App: ComfyUI und Chatterbox), „ComfyUI neu starten“ (bricht einen laufenden Job ab).
- **Notfallzugang ohne Terminal: Cockpit** (`sudo apt install cockpit`, dann `https://<IP>:9090`, Anmeldung mit dem
  Linux-Konto): Dienste neu starten (unter „Dienste“ → „Benutzer“), Protokolle lesen, Terminal im Browser, Rechner neu starten.
- Im Terminal: `systemctl --user status avatargen-app`, `systemctl --user restart avatargen-app`,
  `journalctl --user -u avatargen-app -f`. Entfernen: `.venv/bin/python -m app.services uninstall`.
- Firewall (nur falls `ufw` aktiv ist): Port 7860 für Heimnetz und WireGuard-Netz freigeben, z. B.
  `sudo ufw allow from 192.168.0.0/16 to any port 7860 proto tcp`. Port 7860 nicht im Router ins Internet weiterleiten.

## Desktop-Anwendung (Linux, Pop!_OS)

Statt im Browser läuft die App in einem eigenen Fenster (ca. 620x470) mit Eintrag im Anwendungsmenü.
Ein Klick startet ComfyUI und die Oberfläche, das Schließen des Fensters beendet beides (und gibt den VRAM frei).

```bash
sudo apt install -y python3-gi python3-gi-cairo gir1.2-gtk-3.0 gir1.2-webkit2-4.1 \
     gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-libav
scripts/install_launcher.sh        # pywebview in der venv + Menü-Eintrag mit Icon
scripts/avatargen.sh               # oder direkt starten; --stop beendet eine laufende Instanz
```

Fenster-Rückfall: Ist GTK/WebKit nicht nutzbar, nutzt die App Chromium oder Google Chrome im App-Modus (ohne
Adressleiste). Firefox hat keinen solchen Modus; ohne pywebview und Chromium/Chrome startet die Desktop-Variante nicht
(dann weiter `scripts/start.sh` und den Browser benutzen). Bekannte Grenze: Das Videoabspielen im WebKit-Fenster braucht die
GStreamer-Pakete oben; sonst Chromium/Chrome installieren.

## Tests

```bash
python -m pytest
```

## Bekannte Grenzen
- Die Tests nutzen eine Mock-Stimme und ein simuliertes ComfyUI; echte Piper-Stimmen und der echte Wan-Lauf sind noch nicht getestet.
- Der Wert `trim_frames: 3` stammt aus der offiziellen Vorlage (Fix für das überbelichtete erste Bild); der Zusammenhang mit der Chunk-Zahl ist unklar und wird beim ersten echten Lauf geprüft.
- Die Schritte der Stufen normal/high sowie die Größe der Lightning-LoRA sind Schätzwerte.
