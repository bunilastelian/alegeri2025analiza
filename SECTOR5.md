# Sectorul 5 • Comparație între 2024 și 2025

**Profilul electoral al celor 43 de secții se distingea deja în 2024.** Diferența în favoarea lui George Simion între cele două grupuri era de 18,74 puncte procentuale în primul tur din 2025 și de 20,07 în al doilea. Decalajul a crescut cu aproximativ 1,33 puncte. Prezența a crescut similar în ambele grupuri, cu aproximativ 11 puncte.

## Comparația principală

Grupul A cuprinde cele 43 de secții din afara intervalului regional de 90% în turul al doilea din 2025. În 41 de secții procentul lui Simion depășește limita de sus, în două se află sub limita de jos. Grupul B include cele 153 de secții din interval cu același sediu în toate fișierele. Procentele se calculează din totalurile fiecărui grup.

| Scrutin și indicator | Grup A | Grup B | A minus B, pp |
|---|---:|---:|---:|
| Primar 2024 · Vlad Popescu Piedone | 57,15% | 40,08% | +17,07 |
| Primar 2024 · prezență | 35,52% | 43,84% | −8,32 |
| Prezidențiale 2024 · Călin Georgescu | 27,36% | 17,42% | +9,94 |
| Prezidențiale 2024 · George Simion | 16,14% | 11,37% | +4,77 |
| Prezidențiale 2024 · Elena Lasconi | 20,33% | 29,93% | −9,60 |
| Prezidențiale 2024 · prezență | 38,52% | 52,68% | −14,16 |
| Senat 2024 · AUR | 21,37% | 14,16% | +7,21 |
| Senat 2024 · USR | 12,33% | 19,42% | −7,09 |
| Senat 2024 · prezență | 36,21% | 49,42% | −13,21 |
| T1 2025 · George Simion | 48,73% | 29,99% | +18,74 |
| T1 2025 · prezență | 39,16% | 50,46% | −11,30 |
| T2 2025 · George Simion | 56,30% | 36,23% | +20,07 |
| T2 2025 · prezență | 50,16% | 61,40% | −11,24 |

Numerele 852–1049 sunt prezente în toate cele cinci fișiere. Secțiile 926 și 927 au trecut de la Clubul Copiilor la un sediu cu altă denumire. Dacă le includem după număr, grupul B crește la 155. Diferența la Senat pentru AUR devine 7,20 pp, iar cea din turul al doilea pentru Simion devine 20,12 pp. Denumirea identică a sediului nu garantează menținerea delimitării străzilor.

Cele 43 de secții sunt distribuite în 13 sedii. Școala nr. 134 are opt dintre ele, Școala nr. 136 și Școala Petrache Poenaru câte șapte. Datele descriu zonele deservite. Nu există aici o constatare de nereguli la aceste instituții.

## Ce adaugă istoricul

Am estimat separat procentul lui Simion din T2 folosind regresie ridge locală pe cele 196 de secții. Fiecare dintre cele 31 de sedii a fost exclus pe rând, cu toate secțiile sale, din datele de antrenare. Modelul de bază folosește toate ponderile candidaților T1, prezența T1 și raportul dintre voturile valabile T1 și T2. Extensia adaugă toate ponderile și prezența din cele trei scrutine anterioare. Ambele modele cunosc totalul valabil din T2. Marcajul de depășire nu intră în antrenare.

| Regularizare | Eroare medie absolută doar 2025 | Cu istoric |
|---|---:|---:|
| 0,01 | 1,83 pp | 1,68 pp |
| 0,10 | 1,82 pp | 1,71 pp |
| 1,00 | 2,65 pp | 2,22 pp |

Pentru regularizarea 0,10, eroarea medie absolută în cele 43 de secții scade de la 2,25 la 2,13 pp. Modelul cu istoric încă subestimează procentul lui Simion cu 1,43 pp în medie în acest grup. Estimările locale au o metodologie diferită de cea regională. Comparația relevantă este între coloanele aceluiași rând.

Selecția grupurilor este retrospectivă. Se observă o asociere cu istoricul teritorial, fără identificarea votanților sau a transferurilor individuale. Prezența este b/a în fiecare fișier. Definițiile listelor și condițiile de vot diferă între scrutine. Testul nu exclude alte explicații și nu constituie o verificare a proceselor-verbale originale.

## Date și reproducere

Toate extrasele analizate poartă codul PART. Pentru 2024 am folosit copii arhivate, fără certificare independentă a versiunii finale. Pentru Senat, câmpul voturilor valabile este e, pentru celelalte fișiere c. Suma voturilor individuale corespunde totalului valabil în toate cele 990 de înregistrări.

- [Primar Sector 5, Code for Romania](https://github.com/code4romania/romanian-elections-data/blob/c0b58853e6fd661763c325d9c3037f2177c20a75/csv/pv/LCL-20240609/pv_final_uat_p_b_179187.csv)
- [Prezidențiale 2024, copia arhivată](https://github.com/digitalkosovski/RO_2024/blob/c46f391b8590726e928d80b020dab62124054c5d/1_pv_part_cntry_prsd.csv)
- [Senat 2024, copia arhivată](https://github.com/ierimalin/Romanian-Presidential-Elections-Map2024/blob/bbed67a21e7e906c0d8c4a89b8f33b6560139af3/data/raw/election_data.csv)
- [Turul 1 din 2025](https://drive.google.com/file/d/1LiB1QDutQO-OCK-qMabMKwsklDt1gicp/view) și [turul 2 din 2025](https://drive.google.com/file/d/1rRlfKm2u3N6TckYeDteO1fPAlgoBH9bg/view)

Folosește estimari.csv produs de regional_cli.py. Redenumește copiile conform comenzii de mai jos. Scriptul filtrează SIRUTA 179187 și creează un director nou cu trei fișiere CSV. În sectii.csv, valorile estimate sunt procente, cu regularizare 0,10. Câmpurile goale indică sediile excluse.

```bash
python sector5_history.py local24.csv pres24.csv sen24.csv pv1.csv pv2.csv validare/estimari.csv istoric
```
