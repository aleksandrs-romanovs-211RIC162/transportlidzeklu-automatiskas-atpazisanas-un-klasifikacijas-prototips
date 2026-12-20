## Transportlīdzekļu automātiskās atpazīšanas un klasifikācijas sistēmas prototips

## Studiju informācija

**Rīgas Tehniskā universitāte (RTU)**

**Struktūrvienība:** 33000 Datorzinātnes, informācijas tehnoloģijas un enerģētikas fakultāte

**Studiju programma:** Telemātika un transporta elektroniskās sistēmas

**Studiju nozare:** Telemātika un transporta elektroniskās sistēmas

**Darba autors:** 2. kursa students Aleksandrs Romanovs stud. apl. Nr. 211RIC162

**Zinātniskais vadītājs:** Dr. sc. ing., vadošais pētnieks Aleksandrs Ipatovs

Maģistra darba tēma: Atvērtas transportlīdzekļu automātiskās atpazīšanas un klasifikācijas sistēmas prototipa izstrāde robežkontroles un muitas kontroles nodrošināšanai

Transportlīdzekļu automātiskās atpazīšanas un klasifikācijas sistēmas prototips

Programmēšanas valoda: Python

Maģistra darba praktiskās daļas ietvaros izstrādāts programmatūras prototips transportlīdzekļu automātiskai noteikšanai, klasifikācijai un reģistrācijas numura zīmju teksta atpazīšanai digitālos attēlos.
Prototipa pielietojuma konteksts ir robežkontroles un muitas kontroles procesu tehnoloģiskais atbalsts. Risinājums paredzēts algoritmu integrācijas un eksperimentālai izpētei, nevis izmantošanai kā sertificēta kontroles sistēma.

## Projekta mērķis
Izstrādāt modulāru, uz pieejamiem programmatūras komponentiem balstītu prototipu, kas nodrošina:
- transportlīdzekļu noteikšanu digitālos attēlos;
- transportlīdzekļu klasifikāciju kategorijās car, bus un truck;
- galvenā transportlīdzekļa izvēli, ja attēlā noteikti vairāki objekti;
- reģistrācijas numura zīmes noteikšanu un attēla apgabala izgriešanu;
- numura teksta optisko rakstzīmju atpazīšanu (OCR);
- atpazītā teksta normalizāciju un formāta pārbaudi;
- attēla kvalitātes un semantisko raksturlielumu novērtēšanu;
- apstrādes rezultātu un izpildes laika saglabāšanu.


## Izmantotie modeļi un programmatūras bibliotēkas
1. [Ultralytics YOLO26n](https://docs.ultralytics.com/models/yolo26/) - transportlīdzekļu noteikšanai un klasifikācijai.
2. [yolo-v9-s-608-license-plate-end2end](https://github.com/ankandrew/open-image-models#plate-detection) - reģistrācijas numura zīmju noteikšanai.
3. [FastPlateOCR (cct-s-v2-global-model)](https://ankandrew.github.io/fast-plate-ocr/latest/inference/model_zoo/) - reģistrācijas numuru teksta atpazīšanai (OCR teksta iegūšana).
4. [SigLIP (google/siglip-base-patch16-224)](https://huggingface.co/google/siglip-base-patch16-224) - attēlu semantiskajai analīzei (laikapstākļu, apgaismojuma un skata raksturlielumu novērtēšana).
5. [OpenCV](https://github.com/opencv/opencv) - attēlu analīze (ģeometrijas un attēla kvalitātes rādītāji).
6. [NumPy](https://numpy.org/) — skaitlisko datu apstrādei.


## Programmas faili
 1. main.py - programmas galvenā izpildes secība un rezultātu saglabāšana
2. core_pipeline.py - attēlu nolasīšana, transportlīdzekļu un numura zīmju noteikšana, OCR, normalizācija un validācija
3. image_analysis.py - attēla kvalitātes, objektu ģeometrijas un numura zīmes slīpuma analīze
4. semantic_analysis.py - laikapstākļu, apgaismojuma, transportlīdzekļa skata un numura zīmes redzamības novērtēšana
5. result_analysis.py - diagnostisko rādītāju aprēķināšana, rezultātu apvienošana un vizualizācija
6. evaluation.py - eksperimentālo prognožu salīdzināšana ar atsevišķi saglabātiem etalondatiem

Projekta galvenā programma ir main.py.
Pārējos Python moduļos ir realizēta transportlīdzekļu un numura zīmju atpazīšana, attēlu diagnostika, semantiskā analīze, rezultātu apstrāde un eksperimentālā novērtēšana.
Eksperimentā izmantoto Python bibliotēku versijas norādītas failā environment_final.txt.
Pilnai programmas izpildei nepieciešami atbilstošie modeļi, ievades attēli un Excel datu fails. Atkārtota izpilde var pārrakstīt saglabātos rezultātus, tādēļ pārbaudes ieteicams veikt atsevišķā darba kopijā.

## Eksperimentālie rezultāti
Prototipa galīgais eksperimentālais tests veikts 2026. gada 7. novembrī, izmantojot 120 attēlus.
Testa kopā bija iekļauti:
1. Vieglie automobiļi (car) = 40
2. Autobusi (bus) = 40
3. Kravas transportlīdzekļi (truck) = 40

Kopā = 120 attēli

1. Transportlīdzekļu klasifikācijas precizitāte =85,83 %
2. Numura teksta pilnīga sakritība = 94,17 %
3. Rakstzīmju kļūdu īpatsvars (CER) = 3,17 %
4. Transportlīdzekļa un numura kopējā pareizība = 80,83 %
5. Vidējais viena attēla apstrādes laiks = 3,20 s

Šie rezultāti raksturo konkrēto testēšanas kopu un izmantoto konfigurāciju. Modeļu norādītā pārliecības vērtība (confidence) nav pielīdzināma eksperimentā noteiktajai precizitātei. Diagnostiskais uzticamības rādītājs savukārt nav pareizas atpazīšanas varbūtība.

Etalondati ir saglabāti failā experiment/ground_truth_final_test.xlsx, programmas prognozes un izvērtēšanas rezultāti atrodas logs/ un results/evaluation/.

## Attēlu avoti un pateicība
Eksperimentālajai pārbaudei izmantotās transportlīdzekļu fotoattēlas iegūtas no [Platesmania](https://platesmania.com).
Pirms materiālu publiskošanas tika saņemta vietnes pārstāvja atbilde, kurā uzsvērta prasība norādīt saites uz Platesmania resursu.

Informācija par katru no 120 attēliem ir saglabāta failā [dataset_manifest_final_test.xlsx](https://github.com/aleksandrs-romanovs-211RIC162/transportlidzeklu-automatiskas-atpazisanas-un-klasifikacijas-prototips/blob/main/experiment/dataset_manifest_final_test.xlsx). Tur ir norādīts attēla identifikators, fotoattēla izcelsmes lapas adrese, saite uz attēlu, saite uz autora profilu un citi dati par izcelsmi. Ar šo reģistru var pārbaudīt izmantoto fotoattēlu avotus.
Darba autors pateicas vietnei “Platesmania” un fotoattēlu autoriem par iespēju izmantot attēlus akadēmiskajā pētījumā.
Autortiesības uz fotoattēlām pieder to tiesību īpašniekiem. Atsauces norādīšana nenozīmē, ka attēliem vai to atvasinājumiem tiek piešķirta licence brīvai izmantošanai. Pamatnosacījumi attiecas arī uz izgrieztiem numura zīmju fragmentiem un attēliem ar programmas anotācijām.

## Koda pārbaude
Repozitorija saknes direktorijā Python failu sintaksi var pārbaudīt ar komandu:
```bash
python -m py_compile main.py core_pipeline.py image_analysis.py semantic_analysis.py result_analysis.py evaluation.py
```

Ja visas nepieciešamās bibliotēkas ir instalētas, moduļu importēšanu var pārbaudīt atsevišķi:
```bash
"python -c "import main; print('Moduļu imports: OK')"
```

Sintakses un importēšanas pārbaude negarantē modeļu pilnvērtīgu darbību vai atpazīšanas kvalitāti. Lai programma darbotos pilnvērtīgi, ir nepieciešama saderīga Python vide, atbilstoši modeļi un ieejas dati. Lietotņu saraksts failā environment_final.txt dokumentē eksperimenta veikšanas vidi, taču nenodrošina tieši tādas pašas vides automātisku instalēšanu citā datorā.

**Svarīgi**: main.py izmanto iepriekš noteiktus galīgā eksperimenta izvades ceļus. Palaižot python main.py, var tikt pārrakstīti faili mapēs logs/ un results/final_test/. Atkārtotu eksperimentu ieteicams veikt atsevišķā projekta kopijā, saglabājot sākotnējos rezultātus.

## Licences un izmantošanas nosacījumi
Autora izstrādātais prototipa programmas pirmkods tiek izplatīts saskaņā ar GNU Affero General Public License v3.0 (AGPL-3.0). Pilns licences teksts ir pieejams failā LICENSE.
Programmatūrā tiek izmantotas trešo personu bibliotēkas un iepriekš apmācīti modeļi, kuriem ir atsevišķi licences un izmantošanas nosacījumi. Ultralytics YOLO26 ir pieejams saskaņā ar AGPL-3.0 vai atsevišķu komerciālu licenci. Pārējo komponentu izmantošanas nosacījumi jāievēro atbilstoši to izstrādātāju dokumentācijai.
Programmas pirmkoda licence neattiecas uz trešo personu fotoattelām, modeļu svaru failiem un citiem materiāliem, kuru autortiesības pieder to attiecīgajiem īpašniekiem.
Prototips ir izstrādāts Rīgas Tehniskās universitātes maģistra darba praktiskās daļas ietvaros akadēmiskai izpētei un eksperimentālai pārbaudei. Tas nav paredzēts izmantošanai reālā robežkontroles vai muitas kontroles procesā bez papildu pārbaudēm un pilnveidošanas.
Publiskajā repozitorijā ir pieejams prototipa programmas pirmkods, programmatūras vides apraksts, eksperimentā izmantotie 120 transportlīdzekļu fotoattēli, etalondati, apstrādes rezultāti un attēlu avotu reģistrs. Fotoattēli izmantoti nekomerciāla akadēmiskā pētījuma vajadzībām, pamatojoties uz saraksti ar vietnes Platesmania pārstāvi, kurš atļāva materiālu publiskošanu GitHub ar nosacījumu norādīt atsauces uz avotu. Informācija par attēlu izcelsmi un autoriem ir apkopota failā dataset_manifest_final_test.xlsx. AGPL-3.0 licence attiecas uz autora izstrādāto programmas pirmkodu un nepiešķir papildu izmantošanas tiesības uz trešo personu fotoattēliem un modeļu svariem. Fotoattēlu autortiesības saglabājas to tiesību īpašniekiem. Prototipa atkārtotai izpildei nepieciešama saderīga Python vide un atbilstošie modeļu faili.
