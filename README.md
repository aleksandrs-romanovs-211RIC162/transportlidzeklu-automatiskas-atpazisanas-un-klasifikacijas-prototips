Maģistra studiju programma: Telemātika un transporta elektroniskās sistēmas

2. kursa studenta
Aleksandrs Romanovs
stud. apl. Nr. 211RIC162

Maģistra darba tēma: Atvērtas transportlīdzekļu automātiskās atpazīšanas un klasifikācijas sistēmas prototipa izstrāde robežkontroles un muitas kontroles nodrošināšanai

Transportlīdzekļu automātiskās atpazīšanas un klasifikācijas sistēmas prototips

Rīgas Tehniskā universitāte (RTU)
Studiju virziens: Transporta elektronika un telemātika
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


## Izmantotie modeļi
1. Prototips izstrādāts Python programmēšanas valodā, integrējot šādus risinājumus:
2. YOLO26n (yolo26n.pt) - transportlīdzekļu noteikšanai un klasifikācijai.
3. yolo-v9-s-608-license-plate-end2end - reģistrācijas numura zīmju noteikšanai.
4. FastPlateOCR (cct-s-v2-global-model) - reģistrācijas numuru teksta atpazīšanai (OCR teksta iegūšana).
5. SigLIP (google/siglip-base-patch16-224) - attēlu semantiskajai analīzei (laikapstākļu, apgaismojuma un skata raksturlielumu novērtēšana).
6. OpenCV, NumPy - attēlu analīze (ģeometrijas un attēla kvalitātes rādītāji).


## Programmas moduļi
1. main.py - kopējās apstrādes secības vadība, rezultātu apkopošana un saglabāšana
2. core_pipeline.py - attēlu nolasīšana, transportlīdzekļu un numura zīmju noteikšana, OCR, normalizācija un validācija
3. image_analysis.py - attēla kvalitātes, objektu ģeometrijas un numura zīmes slīpuma analīze
4. semantic_analysis.py -laikapstākļu, apgaismojuma, transportlīdzekļa skata un numura zīmes redzamības novērtēšana
5. result_analysis.py -diagnostisko rādītāju aprēķināšana, rezultātu apvienošana un vizualizācija
6. evaluation.py - eksperimentālo prognožu salīdzināšana ar atsevišķi saglabātiem etalondatiem


## Eksperimentālie rezultāti
Prototipa galīgais eksperimentālais tests veikts 2026. gada 7. novembrī, izmantojot 120 attēlus.
Testa kopā bija iekļauti:
1. Vieglie automobiļi (car) = 40
2. Autobusi (bus) = 40
3. Kravas transportlīdzekļi (truck) = 40
Kopā = 120

1. Transportlīdzekļu klasifikācijas precizitāte =85,83 %
2. Numura teksta pilnīga sakritība = 94,17 %
3. Rakstzīmju kļūdu īpatsvars (CER) = 3,17 %
4. Transportlīdzekļa un numura kopējā pareizība = 80,83 %
5. Vidējais viena attēla apstrādes laiks = 3,20 s

Projekta galvenā programma ir main.py.
Pārējos Python moduļos ir realizēta transportlīdzekļu un numura zīmju atpazīšana, attēlu diagnostika, semantiskā analīze, rezultātu apstrāde un eksperimentālā novērtēšana.
Eksperimentā izmantoto Python bibliotēku versijas norādītas failā environment_final.txt.
Pilnai programmas izpildei nepieciešami atbilstošie modeļi, ievades attēli un Excel datu fails. Atkārtota izpilde var pārrakstīt saglabātos rezultātus, tādēļ pārbaudes ieteicams veikt atsevišķā darba kopijā.


## Piezīme
Prototips ir izstrādāts pētniecības un eksperimentālās pārbaudes vajadzībām. Tas nav paredzēts kā gatava produkcijas sistēma izmantošanai robežkontroles vai muitas kontroles infrastruktūrā.
Trešo pušu modeļiem, bibliotēkām un attēliem var būt atšķirīgi izmantošanas un izplatīšanas nosacījumi.
 