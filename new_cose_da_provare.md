# 🧪 Cose da provare

Lista delle prossime mosse, in ordine di importanza. Ogni prova parte da un'ipotesi e si valuta sempre con la stessa procedura.

## ✅ Regole per non gonfiare i risultati

1. **Una modifica si tiene solo se migliora su tutti i seed**, non solo in media
2. **Il public score di Kaggle si usa solo come controllo** di errori grossi, mai per scegliere tra due versioni
3. **Poche prove, motivate**: ogni esperimento nasce da un'ipotesi (EDA o diagnosi), non da tentativi a caso

## 📋 Lista

| # | Stato | Cosa fare | Perché | Guadagno atteso | Come evitare risultati gonfiati |
|:-:|:-:|---|---|:-:|---|
| 1 | ⬜ | **Validazione a 5 seed** con la stessa procedura della submission (soglia per seed e quota di churner previsti) | Le differenze ora sono piccole, serve una misura meno rumorosa | Nessuno, ma confronti affidabili | Seed fissi e confronto a coppie per tutti gli esperimenti |
| 2 | ⬜ | **Più cutoff nel training** (uno ogni 3 o 4 giorni da metà ottobre) | Più churner da cui imparare (oggi circa 2.300) | 🟢 Medio | In validazione solo cutoff con finestra di label che finisce prima del 10/11 |
| 3 | ⬜ | **Feature di volume più stabili**: canzoni per giorno attivo, canzoni per sessione | `n_songs_14d` sul test è più alta del 39%, i rapporti si spostano meno | 🟡 Piccolo/medio | Tenere solo se vince su tutti i seed |
| 4 | ⬜ | **Adversarial validation**: distinguere gli utenti del 10/11 da quelli del test | Misura quanto il test è diverso e quali feature si spostano | 🔵 Indiretto | Nessun rischio, non tocca il modello |
| 5 | ⬜ | **Confronto modelli**: random forest, LightGBM, media logistic + gradient boosting | Giustificare la scelta del modello; la media spesso stabilizza | 🟡 Piccolo | Pochi modelli, parametri di default, stessi seed |
| 6 | ⬜ | **Informazioni nuove**: dispositivo (`userAgent`), area (`location`), durata sessioni | Unica fonte di segnale non ancora usata | ⚪ Incerto | Prima controllo EDA, poi forward selection con poche candidate |
| 7 | ⬜ | **Tuning leggero** del gradient boosting | Solo dopo aver fissato le feature | 🟡 Piccolo | Griglia piccola (circa 9 combinazioni), deve vincere su tutti i seed |
| 8 | ⬜ | **Scelta finale e submission** in un file `.py` riproducibile | Una procedura sola, senza errori | Nessuno, ma evita sbagli | Scegliere in base alla validazione, non al public score |
| 9 | ⬜ | *(Opzionale)* **Modello di sopravvivenza** | Approccio diverso, interessante per il report | ⚪ Incerto | Stessa validazione degli altri |

**Legenda guadagno:** 🟢 medio · 🟡 piccolo · 🔵 indiretto · ⚪ incerto
**Legenda stato:** ⬜ da fare · 🔄 in corso · ✅ fatto · ❌ scartato

## 📊 Risultati

| Versione | Modifica | Balanced accuracy (media seed) | Public score | Note |
|---|---|:-:|:-:|---|
| v2 | 8 feature dall'EDA | 0,67 | | |
| v3 | + quote su tutta la storia | 0,68 | 0,652 | Soglia fissa 0,41 |
| v3 | Soglia a quota fissa (39%) | 0,68 | 0,669 | |