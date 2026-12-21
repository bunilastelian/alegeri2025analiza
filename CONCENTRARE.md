# Concentrare administrativă și controale aritmetice

Fișierele pv_part_cntry_prsd_t1.csv și pv_part_cntry_prsd_t2.csv au codul PART. Analiza se limitează la versiunea citită din linkurile proiectului. Nu confirmă rezultatele finale, cauzele diferențelor sau opțiunile individuale. Verificarea documentară necesită procesele-verbale și eventualele rectificări.

## Cele două întrebări

1. Sunt mai frecvente depășirile în secțiile cu observații aritmetice? Dintre cele 19.605 secții evaluate, 97 prezintă neconcordanțe R6/R7 în cel puțin un tur. Șapte ies din intervalul regional de 90%. Reperul este 8,91 suprapuneri, respectiv 5,85 după stratificare suplimentară pe mărime. Niciun test nu arată un exces semnificativ. Rubrica J se testează separat. Nouă depășiri au observația J, dintre care trei au și R6/R7. În total sunt 13 secții distincte cu depășire și cel puțin o observație.
2. Sunt concentrate depășirile în anumite localități? Din 1.104 localități și sectoare cu minimum cinci secții evaluate, patru trec pragul de 0,05 după corecția Holm în testul principal. Sectorul 5 este singurul care trece pragul în ambele variante. În 41 de secții depășirea este în sus pentru Simion, în două în jos. Niciuna dintre cele 43 nu prezintă neconcordanțe R6/R7. Secția 856 are o diferență J de un buletin în T2.

## Interpretare

- În suprapuneri, R6/R7 indică diferența b + f − e dintre prezență plus buletinele neutilizate/anulate și buletinele primite. Se numără o dată pe secție. J indică b − c − d pozitiv și necesită verificarea explicației. Aceste valori nu măsoară voturi atribuite unui candidat.
- Abaterea GS este procentul observat minus procentul estimat pentru George Simion în T2, în puncte procentuale. Pentru Nicușor Dan semnul se inversează.
- Se păstrează numărul de depășiri în fiecare combinație regiune–lot. Sub ipoteza distribuirii aleatorii în aceste grupe, numărul de depășiri dintr-o localitate are distribuție hipergeometrică în fiecare grupă. Distribuțiile se combină prin convoluție. Testul unilateral evaluează un exces. Varianta de sensibilitate mai separă grupele după voturile valabile T2 la pragurile 100, 250, 500, 1.000.
- Corecția Holm se aplică separat celor 1.104 teste locale și celor două teste de suprapunere, separat pentru fiecare variantă. Celulele goale ale localităților mici indică teste neefectuate. Nu se testează localități din diaspora deoarece câmpul disponibil este țara.
- Testele sunt exploratorii. Dependența geografică și diferențele de compoziție electorală pot încălca ipoteza distribuirii aleatorii. O concentrare poate semnala că modelul descrie insuficient o comunitate. Comparațiile sunt între unități administrative, fără coordonate GPS.
- Pentru reproducere rulează regional_cli.py conform VALIDARE.md. În interfață, testele de suprapunere rămân globale chiar dacă filtrezi regiunile.
