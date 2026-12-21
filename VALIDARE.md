# Validarea regională

Din directorul proiectului, cu Python 3.10+ și NumPy 1.22+ instalat, rulează

```bash
python regional_cli.py pv_part_cntry_prsd_t1.csv pv_part_cntry_prsd_t2.csv validare
python -m unittest
```

Alege un director de ieșire nou. Comanda scrie fișierele CSV pentru estimări, coeficienți, excluderi și rânduri fără corespondent, dacă există. Folosește CSV-urile originale UTF-8 cu antetele AEP. În aplicația Streamlit, activează „Estimează automat pe secții comparabile”.

## Cum se interpretează

- Asocierea cere același județ, număr, localitate și nume de secție. Modificările de sediu se verifică separat.
- Modelul folosește secții cu totaluri valabile pozitive, candidați reconciliați și totaluri de buletine care nu depășesc prezența. Observațiile J și R6/R7 rămân în audit. Numărătorile R6 și R7 sunt echivalente.
- Regiunile sunt județele, Bucureștiul și fiecare țară din diaspora cu cel puțin 60 de secții eligibile. În configurația originală, câmpul uat_name reprezintă țara pentru străinătate. Datele nu furnizează distanțe fizice.
- Fiecare regiune folosește cinci loturi deterministe. La fiecare rotație, trei loturi antrenează, unul calibrează, iar unul testează. Rezultatul GS al unei secții nu participă la antrenarea sau calibrarea propriei estimări. Evaluarea măsoară generalizarea în interiorul regiunii, cu alte secții din aceeași localitate posibil prezente în antrenare.
- Proporțiile T1 se ajustează proporțional la scădere. La creștere, diferența netă de voturi valabile formează un grup suplimentar. Ipoteza ignoră intrările și ieșirile simultane. Totalul valabil T2 este cunoscut. Analiza este retrospectivă.
- Regresia minimizează suma erorilor pătratice pe proporțiile GS plus 0,2 ori suma pătratelor distanțelor coeficienților față de 0,5. Coeficienții sunt limitați la [0, 1]. Ponderile mici sau corelate pot face coeficienții individuali instabili. Modelul nu identifică transferuri individuale.
- Pentru m secții de calibrare se ia eroarea absolută de rang ceil(0,90 × (m + 1)), în ordine crescătoare. Intervalul simetric se limitează la 0–100%. Acoperirea nominală de 90% depinde de comparabilitatea secțiilor. Dependențele geografice o pot afecta. Abaterile pot fi explicate de variabilitate sau de limitele modelului.
- Reperul regional este media neponderată a procentelor GS din antrenare. Reperul local se afișează numai dacă există cel puțin trei secții de antrenare în aceeași localitate. Pentru diaspora, acesta este reperul țării.

## Verificare cu fișierele din aplicație

Fișierele analizate poartă codul PART. Verifică versiunea la sursă înainte de a publica rezultate. Cele 19.944 de rânduri pe tur dau 19.935 de perechi stricte. Celelalte nouă sedii pe tur au denumiri schimbate. Pragul regional exclude încă 330 de perechi.

| Domeniu | Secții | Eroare medie absolută (pp) | Eroare reper (pp) | În afara intervalului |
|---|---:|---:|---:|---:|
| Regiuni eligibile | 19.605 | 4,18 | 11,17 | 1.828 |
| Buzău | 425 | 4,09 | 8,73 | 37 |

Fiecare secție are pondere egală. Rezultatele se referă doar la fișierele testate. Nu se poate deduce existența fraudei din depășirea intervalului.
