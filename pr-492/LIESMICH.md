# PR #492 — Website-Änderungen für BaFin (Rechtsprüfung 18.12.2026)

Vorher/Nachher-Bilder bei 1440 px und 390 px, erzeugt mit Playwright/Chromium.
Vorher-Stand: `main` bei `d4f673a` (vor PR #492).
Nachher-Stand: Zweig `claude/bafin-aenderungen-d4f673a`.

JPEG, breite auf 1600 px limitiert; bei langen Module-Seiten clip auf Höhe 3000 px (statt fullPage), damit die PNG-Quelle den 32 KP-Höhenlimit nicht sprengt.

| Datei | Was zu sehen ist | Nr. der Rechtsprüfung |
|---|---|---|
| index-1440-vorher.jpg · index-1440-nachher.jpg | Startseite bei 1440: Mockup „Muster Industrie AG" mit neuer Zeile „Einordnung nach deinen Annahmen"; DCF-Kachel „Abstand zum Kurs"; „Gewichteter Wert"; „Welchen Wert ergibt deine Rechnung?"; „Was planst du als Nächstes?"; Punkt im Selbst-anlegen-Abschnitt „Einstiegsplan in Tranchen, mit deinen Auslösern und deinem Falsifikationsniveau" | 8, 11, 19, 45, 51, 69 |
| index-390-vorher.jpg · index-390-nachher.jpg | Startseite bei 390: dieselben Stellen am Handy | 8, 11, 19, 45, 51, 69 |
| fair-value-pro-1440-vorher.jpg · fair-value-pro-1440-nachher.jpg | Produktseite Fair Value Pro bei 1440: Mockup „Unterbewertet" mit neuer Zeile „Einordnung nach deinen Annahmen"; Qualitätsnote-Text neu; „FCF-Rendite + Wachstum" (2×); DCF-Kachel „Abstand zum Kurs"; Szenarien „Bär/Basis/Bulle" mit Annahmen-Suffix; „Gewichteter Wert"; „ROIC über WACC"; H2 „Welchen Wert ergibt deine Rechnung für eine Aktie?"; H2 „Wer rechnet, entscheidet bewusster." | 121, 124, 129, 132, 133, 145, 147, 148, 149, 150, 151 |
| fair-value-pro-390-vorher.jpg · fair-value-pro-390-nachher.jpg | Fair Value Pro bei 390: dieselben Stellen am Handy; Pro-Ansicht aufgeklappt; Kachel „DCF Fairer Wert" dreizeilig und „FCF-Rendite + Wachstum" zweizeilig sind erwartet (per Nr. 183 abgenommen) | 121, 124, 129, 132, 133, 145, 147, 148, 149, 150, 151 |
| portfolio-tracker-1440-vorher.jpg · portfolio-tracker-1440-nachher.jpg | Portfolio Tracker bei 1440: Spaltenkopf im Hero-Mockup „Einordnung" → „Einordnung nach deinen Annahmen"; H2 „Die meisten Anleger wissen, was sie haben — aber nicht, wie es zu ihrem Fairen Wert steht."; Absatz unter der Karte zum „Einordnung"-Problem jetzt mit „„Einordnung nach deinen Annahmen"" | portfolio-tracker:451, 169, 171 |
| portfolio-tracker-390-vorher.jpg · portfolio-tracker-390-nachher.jpg | Portfolio Tracker bei 390: Spaltenkopf bricht nun in zwei Zeilen (`white-space:normal; min-width:139px`); Kopfzeile wird 31 → 45 px, andere Spalten unverändert (Name 78 px, Einordnung 139 px) | portfolio-tracker:451, 169, 171 |
| investment-planner-1440-vorher.jpg · investment-planner-1440-nachher.jpg | Investment Planner bei 1440: H2 „Ein Fairer Wert allein reicht nicht. Du willst auch festhalten, wann und warum du kaufst."; Rebalancing-Planer „zeigt den Abstand je Ziel in €"; Karte „Verkaufsprüfung" → „Gilt deine These noch? Deine Gründe von damals gegen die heutige Lage."; Karte „Rebalancing" → „Soll gegen Ist über alle Depots, mit dem Abstand in Euro je Ziel." | 203, investment-planner:438, 210, 211 |
| investment-planner-390-vorher.jpg · investment-planner-390-nachher.jpg | Dieselben Stellen am Handy | 203, 438, 210, 211 |
| plaene-1440-vorher.jpg · plaene-1440-nachher.jpg | Pläne bei 1440: Abschnitt „Perspektivwechsel", Beispiel-Karte neu „Wer zu teuer kauft, braucht nach einem Rückgang mehr Anstieg, um ihn wieder aufzuholen."; Realität-Karte neu „Ob und wann ein Kurs seinen Fairen Wert erreicht, ist offen." | 241, 243 |
| plaene-390-vorher.jpg · plaene-390-nachher.jpg | Dieselben Stellen am Handy | 241, 243 |
| partner-1440-vorher.jpg · partner-1440-nachher.jpg | Partner bei 1440: Abschnitt „Was GO:BETTER ist" neuer Lead-Satz zum Investment Planner („Positionsgröße, Einstieg in Tranchen und die spätere Prüfung"); Kurzbeschreibung Investment Planner im `.pt3`-Raster zeigt „„Einordnung nach deinen Annahmen" je Position …"; Abschnitt „Daten und Schlüssel": „Datenanbieter: Financial Modeling Prep (Partner-Link, 25 % Rabatt in der App)." | 255, 260, 278 |
| partner-390-vorher.jpg · partner-390-nachher.jpg | Dieselben Stellen am Handy | 255, 260, 278 |
| modul-01-1440-vorher.jpg · modul-01-1440-nachher.jpg | Modul 01 Grundlagen bei 1440: Regel 1 neu „Ab 15:30 Uhr ist die Nasdaq offen; dann beruht der Preis auf dem echten US-Kurs." | 403 |
| modul-01-390-vorher.jpg · modul-01-390-nachher.jpg | Dasselbe am Handy | 403 |
| modul-02-1440-vorher.jpg · modul-02-1440-nachher.jpg | Modul 02 Fundamentalanalyse bei 1440: H1 „Was ist ein Unternehmen wert?" (ohne „wirklich"); Beispiel-Tabelle Umsatzqualität, zwei Zellen neutral („Bürosoftware im Abo, Softwarelizenzen" / „Mitgliedschaften im Großhandel, Kartenzahlungen"); Praxisbeispiel Visa im Perfektum (Stand 2024); Moat-Tabelle fünf Zeilen entnamt; „Das Beispiel zeigt beide Kennzahlen zusammen …"; Fußnote „… bedeutungslos, weil die Geschäftsmodelle verschieden sind …"; „Bei Apple steckt ein großer Teil des Geschäfts in Marke, Ökosystem und Kundenbindung …" | 432, 437, 438, 444, 456, modul-02:1116, 461 |
| modul-02-390-vorher.jpg · modul-02-390-nachher.jpg | Dasselbe am Handy | 432, 437, 438, 444, 456, 1116, 461 |
| modul-05-1440-vorher.jpg · modul-05-1440-nachher.jpg | Modul 05 Risikomanagement bei 1440: Kern-Zeile in der Allokations-Tabelle neu „Unternehmen mit hoher Qualität, breitem Burggraben, geringerer Schwankung und langer Haltedauer." | 559 |
| modul-05-390-vorher.jpg · modul-05-390-nachher.jpg | Dasselbe am Handy | 559 |

## Stil-/Layout-Zugaben

- `.eo-label`-Span im Mockup der Startseite (`index.html`, in `.sub`) und auf fair-value-pro.html (in `.eob`): eigene Zeile über dem Wort, Mono-Caps 11 px, `flex-basis:100%; order:-1`, Farbe `--mu` bzw. `--am`.
- `portfolio-tracker.html`: `.pt-eo` Spaltenkopf-Klasse, bei `max-width:599px` `white-space:normal; min-width:139px`.

## Nicht in diesem PR
- `styleguide.html` wurde gelöscht und aus `_config.yml` entfernt (war ohnehin via `exclude` nicht veröffentlicht, Datei nun ganz weg).
- Kundenstimmen (Marc S., Moritz M.) unverändert (per Vorgabe).
- Abschnitt 2 der Rechtsprüfungsliste nicht angefasst (per Vorgabe).
