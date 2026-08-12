# Addestrare Spot con braccio su Google Colab

Questa guida accompagna passo passo chi usa Google Colab per la prima volta.
L'obiettivo è allenare `SpotArmFlatTerrainJoystick` partendo dalla policy di
Spot già arrivata a `model_3050.pt`, senza usare la GPU del proprio PC.

La guida riguarda il notebook
[`spot_rsl_rl_colab.ipynb`](spot_rsl_rl_colab.ipynb). Il notebook e il codice
del repository sono la fonte di verità; questa pagina deve essere aggiornata
se cambiano le celle, le variabili di configurazione o le directory delle run.

## 1. Preparare GitHub, Colab e Google Drive

Colab non può leggere le modifiche che si trovano soltanto sul PC: deve
scaricarle da un repository raggiungibile su Internet. In questo caso conviene
usare un **fork** (una copia di MuJoCo Playground sotto il proprio account
GitHub), con un **branch** dedicato (una linea di lavoro separata chiamata
`spot-arm-colab`). I passaggi sono i seguenti.

1. Aprire nel browser il repository ufficiale
   [`google-deepmind/mujoco_playground`](https://github.com/google-deepmind/mujoco_playground),
   premere **Fork** in alto a destra e selezionare il proprio account come
   **Owner** (l'account che diventerà proprietario della copia). Lasciare
   `mujoco_playground` come nome, mantenere selezionata l'opzione che copia il
   solo branch predefinito e premere **Create fork**. Al termine si deve vedere
   una pagina simile a:

   ```text
   https://github.com/<UTENTE>/mujoco_playground
   ```

   Sostituire sempre `<UTENTE>` con il proprio nome utente GitHub, senza le
   parentesi angolari. Creare un fork non modifica il repository ufficiale
   (la propria copia può essere cambiata liberamente).

2. Collegare il fork al clone già presente sul PC. Aprire un terminale ed
   eseguire:

   ```bash
   cd /home/marco/mujoco_playground
   git remote -v
   git remote add fork https://github.com/<UTENTE>/mujoco_playground.git
   git remote -v
   ```

   Un **remote** è semplicemente un nome locale associato all'indirizzo di un
   repository online. In questo progetto `origin` continua a indicare il
   repository ufficiale, mentre `fork` indica la propria copia. Dopo l'ultimo
   comando devono quindi apparire entrambi. Se compare l'errore
   `remote fork already exists`, controllare l'indirizzo esistente con
   `git remote -v`; se è sbagliato, correggerlo con:

   ```bash
   git remote set-url fork https://github.com/<UTENTE>/mujoco_playground.git
   ```

3. Preparare il **commit** (un'istantanea delle modifiche che Git può
   pubblicare). Il comando seguente seleziona soltanto i sorgenti, i test e i
   documenti necessari, evitando file generati come `rollout.mp4`:

   ```bash
   git add \
     learning/README.md \
     learning/train_rsl_rl.py \
     learning/checkpoint_sync.py \
     learning/checkpoint_sync_test.py \
     learning/evaluate_rsl_rl.py \
     learning/notebooks/README.md \
     learning/notebooks/spot_rsl_rl_colab.ipynb \
     mujoco_playground/__init__.py \
     mujoco_playground/_src/locomotion/__init__.py \
     mujoco_playground/_src/locomotion/spot/base.py \
     mujoco_playground/_src/locomotion/spot/joystick.py \
     mujoco_playground/_src/locomotion/spot/joystick_arm_test.py \
     mujoco_playground/_src/locomotion/spot/spot_constants.py \
     mujoco_playground/config/locomotion_params.py \
     pyproject.toml \
     rsl-rl-constraints.txt
   git status --short
   ```

   `git add` non carica ancora nulla su GitHub: inserisce i file nella
   **staging area** (l'elenco di ciò che entrerà nel prossimo commit).
   `git status --short` permette di controllare l'elenco prima di procedere.
   Non usare `git add .` in questa situazione, perché includerebbe anche file
   non necessari presenti nella cartella.

4. Creare il commit e pubblicarlo nel branch remoto:

   ```bash
   git commit -m "Add SpotArm Colab training workflow"
   git push -u fork HEAD:spot-arm-colab
   ```

   `HEAD` indica il commit appena creato, `spot-arm-colab` è il nome del branch
   che verrà creato nel fork e `-u` memorizza il collegamento per i push
   successivi. Se Git non conosce ancora nome ed email dell'autore, mostra i
   due comandi `git config` da eseguire; usare il proprio nome e l'email
   associata a GitHub, quindi ripetere il commit.

   Se Git richiede una password durante il push HTTPS, non usare la password
   dell'account: GitHub accetta un personal access token al suo posto. È anche
   possibile autenticarsi tramite GitHub CLI o Git Credential Manager (due
   strumenti che aprono una procedura di accesso e conservano le credenziali
   in modo più comodo). Un token deve essere trattato come una password e non
   deve mai essere scritto nel README, nel notebook o in un commit.

5. Aprire il proprio fork nel browser, scegliere il branch
   `spot-arm-colab` dal menu dei branch e verificare che esistano almeno
   `learning/notebooks/spot_rsl_rl_colab.ipynb` e il nuovo ambiente SpotArm.
   Solo dopo questo controllo Colab potrà scaricare il codice corretto. La
   guida ufficiale di GitHub approfondisce la
   [creazione di un fork](https://docs.github.com/en/pull-requests/how-tos/work-with-forks/fork-a-repo)
   e la [gestione dei remote](https://docs.github.com/en/get-started/git-basics/about-remote-repositories).

Aprire poi Google Drive, creare in `Il mio Drive` la cartella
`mujoco_playground_runs` e caricarvi questa cartella locale:

```text
/home/marco/mujoco_playground_runs/
└── SpotFlatTerrainJoystick-20260807-143722-resumeSFTJ-1/
    └── model_3050.pt
```

È sufficiente che la cartella caricata contenga `model_3050.pt`; gli altri
checkpoint e i file di configurazione possono essere conservati come storico.
Il nome della cartella deve rimanere identico.

Da Google Colab scegliere **File > Apri notebook > GitHub**, indicare
`<UTENTE>/mujoco_playground` e aprire
`learning/notebooks/spot_rsl_rl_colab.ipynb`. Selezionare infine
**Runtime > Cambia tipo di runtime > GPU**.

Il fork del repository pubblico di MuJoCo Playground è normalmente pubblico,
quindi il notebook può clonarlo senza credenziali. Se invece il codice viene
pubblicato in un proprio repository privato, da GitHub aprire **Settings >
Developer settings > Personal access tokens > Fine-grained tokens**, creare
un token limitato a quel repository e con permesso di lettura dei contenuti,
quindi copiarlo subito (GitHub non mostra nuovamente il valore completo). In
Colab aprire il pannello **Secrets** con l'icona della chiave, aggiungere il
nome `GITHUB_TOKEN`, incollare il token nel campo del valore e abilitare
l'accesso per il notebook. Questo secret serve soltanto a scaricare il
repository privato e non deve essere inserito direttamente in una cella. La
procedura completa e le precauzioni sono descritte nella guida ufficiale sui
[personal access token](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens).

## 2. Configurare il fine-tuning

Eseguire la cella che monta Google Drive, autorizzare l'accesso e modificare la
cella **Configurazione della campagna** in questo modo:

```python
REPO_URL = 'https://github.com/<UTENTE>/mujoco_playground.git'
REVISION = 'spot-arm-colab'
ENV_NAME = 'SpotArmFlatTerrainJoystick'
RUN_NAME = 'SpotArmFlatTerrainJoystick-finetune-seed1'
LOAD_RUN_NAME = 'SpotFlatTerrainJoystick-20260807-143722-resumeSFTJ-1'
NUM_ENVS = 4096
MAX_ITERATIONS = 1000
SAVE_INTERVAL = 50
SEED = 1
CHECKPOINT_NUM = -1
DRIVE_ROOT = '/content/drive/MyDrive/mujoco_playground_runs'
LOCAL_ROOT = '/content/mujoco_playground_runs'
```

`REPO_URL` e `REVISION` devono indicare il fork e il branch realmente
pubblicati. `RUN_NAME` è il nome della nuova run SpotArm, mentre
`LOAD_RUN_NAME` indica la baseline da caricare. `CHECKPOINT_NUM = -1` seleziona
il checkpoint con numero più alto e `MAX_ITERATIONS` indica quante iterazioni
aggiungere in questa sessione, non il numero totale finale.

Per allenare da zero, non caricare la baseline e impostare
`LOAD_RUN_NAME = RUN_NAME`: se quella cartella non esiste ancora in Drive, il
notebook crea una nuova rete. Il fine-tuning da `model_3050.pt` è invece il
percorso consigliato perché osservazioni e 12 azioni delle zampe sono
compatibili con il nuovo ambiente.

## 3. Eseguire il notebook passo passo

Eseguire le celle dall'alto verso il basso, una alla volta:

1. **Montaggio di Drive:** collega lo spazio persistente al runtime Colab.
2. **Configurazione:** definisce repository, ambiente, run e durata della
   sessione.
3. **Clone:** scarica il fork e seleziona esattamente `REVISION`.
4. **Installazione:** mostra la GPU con `nvidia-smi` e installa MuJoCo
   Playground, JAX, PyTorch e RSL-RL.
5. **Verifica:** deve mostrare un dispositivo GPU, il nome della GPU e `True`
   per la presenza di `SpotArmFlatTerrainJoystick`.
6. **Ripristino:** copia la baseline da Drive al disco veloce di Colab. Per il
   fine-tuning deve comparire `Ripristinata ...`; se compare
   `Nessun checkpoint persistente`, controllare nome e posizione della
   cartella prima di continuare.
7. **Training:** carica `model_3050.pt` e avvia PPO. Nel log devono comparire
   `Loading model from checkpoint` e il percorso del modello. Ogni 50
   iterazioni viene creato un checkpoint e copiato automaticamente in Drive.
8. **Evaluation:** usa l'ultimo checkpoint della nuova run ed esporta i
   risultati numerici in formato CSV e JSON.

La cella di training usa `/content/mujoco_playground_runs` per le scritture
frequenti, perché è più veloce di Drive. Il mirror persistente si trova in
`MyDrive/mujoco_playground_runs`: se Colab interrompe la sessione, rimane
disponibile almeno l'ultimo checkpoint completato.

## 4. Come funziona la rete, risultati e ripresa

Il flusso completo è:

```text
baseline su Drive -> copia locale -> training PPO -> checkpoint locale
                                             -> copia su Drive -> evaluation
```

La policy riceve le osservazioni del robot e il comando di velocità, quindi
produce 12 azioni per le zampe. Il critic usa informazioni aggiuntive solo
durante il training. Il braccio aggiunge massa e inerzia al modello, ma viene
mantenuto nella posa `home` e non aggiunge azioni alla rete. RSL-RL aggiorna
actor e critic con PPO simulando migliaia di robot in parallelo.

I risultati sono salvati in
`MyDrive/mujoco_playground_runs/<RUN_NAME>`:

| File | Contenuto |
| --- | --- |
| `model_<numero>.pt` | rete, normalizzatori e stato dell'ottimizzatore |
| `training_config.json` | configurazione PPO usata dalla run |
| `run_metadata.json` | ambiente, seed, GPU, versioni e commit Git |
| `events.out.tfevents.*` | metriche leggibili con TensorBoard |
| `evaluation_model_<numero>.csv` | risultati delle singole prove |
| `evaluation_model_<numero>.summary.json` | medie riassuntive dell'evaluation |

Per continuare la stessa run in una nuova sessione, lasciare invariato
`RUN_NAME` e impostare `LOAD_RUN_NAME = RUN_NAME`. Il notebook copierà da
Drive la run SpotArm, selezionerà l'ultimo `model_*.pt` e aggiungerà altre
`MAX_ITERATIONS`.

| Problema | Soluzione |
| --- | --- |
| `nvidia-smi` fallisce | Attivare la GPU da **Runtime > Cambia tipo di runtime** e riavviare le celle. |
| Errore `out of memory` o `OOM` | Ridurre `NUM_ENVS` da 4096 a 2048, poi 1024, 512 o 256 e rieseguire la cella di training. |
| Il clone del fork privato fallisce | Controllare il secret `GITHUB_TOKEN`, i suoi permessi e l'accesso del notebook al secret. |
| La verifica dell'ambiente stampa `False` | `REVISION` non contiene le modifiche SpotArm: pubblicare o selezionare il branch corretto. |
| La baseline non viene ripristinata | Controllare che cartella e `LOAD_RUN_NAME` coincidano e che `model_3050.pt` sia direttamente al loro interno. |
| L'evaluation non trova modelli | La cella di training non ha ancora completato un checkpoint; correggere l'errore e rilanciarla. |
