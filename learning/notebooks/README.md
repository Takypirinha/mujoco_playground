# Training SpotArm con RSL-RL su Google Colab

Questa guida descrive il workflow del notebook
[`spot_rsl_rl_colab_v2.ipynb`](spot_rsl_rl_colab_v2.ipynb), destinato al
training di `SpotArmFlatTerrainJoystick` e `SpotFlatTerrainJoystick` su GPU
Colab. Il notebook e gli entry point in `learning/` sono la fonte di verità;
la guida va aggiornata quando cambiano celle, flag o struttura delle run.

## Prerequisiti

- il branch `spot-arm-colab` deve essere pubblicato nel fork indicato da
  `REPO_URL`;
- Colab deve usare un runtime GPU;
- Google Drive deve contenere la cartella `mujoco_playground_runs`;
- per un fork privato, il token di sola lettura va salvato nel secret Colab
  `GITHUB_TOKEN`, mai scritto nel notebook.

Aprire il notebook dal branch GitHub oppure usare il badge **Open in Colab**
presente nella prima cella. Il clone viene aggiornato senza cambiare la
directory globale del kernel: ogni comando che dipende dal repository riceve
esplicitamente la propria directory di lavoro.

## Flusso del notebook

Le sezioni vanno eseguite dall'alto verso il basso:

1. **Storage e repository:** monta Drive e definisce fork, branch e directory.
2. **Setup runtime:** clona o aggiorna il repository, installa le dipendenze e
   verifica JAX, CUDA e la registrazione di SpotArm.
3. **Campagna:** definisce run, checkpoint sorgente, budget e override.
4. **Ripristino:** copia su storage locale la run richiesta. Un checkpoint
   mancante genera un errore e non avvia accidentalmente una nuova policy.
5. **Riepilogo:** mostra commit, modalità, sorgente, GPU e override effettivi.
6. **TensorBoard e training:** avvia un solo pannello dinamico sulla directory
   corrente e poi esegue RSL-RL.
7. **Evaluation:** seleziona l'ultimo checkpoint persistito e produce CSV e
   JSON di riepilogo.

Il trainer scrive frequentemente in `LOCAL_ROOT`; dopo ogni salvataggio copia
atomicamente su `DRIVE_ROOT` checkpoint, eventi TensorBoard e configurazioni.

## Nuova run, fine-tuning e resume

`LOAD_RUN_NAME` decide la modalità:

| Valore | Modalità | Comportamento |
| --- | --- | --- |
| stringa vuota | nuova run | inizializzazione casuale |
| nome diverso da `RUN_NAME` | fine-tuning | carica la run sorgente e salva nella nuova run |
| uguale a `RUN_NAME` | resume | continua la stessa run persistita |

`CHECKPOINT_NUM = -1` sceglie il modello col numero più alto; un valore
positivo richiede esattamente `model_<numero>.pt`. `MAX_ITERATIONS` indica le
iterazioni aggiuntive della sessione corrente.

Per usare la policy SpotArm `model_4049.pt`, collocarla direttamente in una
directory di run sotto Drive, per esempio:

```text
MyDrive/mujoco_playground_runs/
└── SpotArmFlatTerrainJoystick-source/
    ├── model_4049.pt
    ├── training_config.json
    ├── run_metadata.json
    └── checkpoints/
        └── config.json
```

Impostare poi `LOAD_RUN_NAME = 'SpotArmFlatTerrainJoystick-source'` e un
`RUN_NAME` diverso. I JSON sono fortemente raccomandati perché permettono
all'evaluator di ricostruire esattamente ambiente e architettura; per run
storiche prive di JSON viene usato il preset corrente.

## Ricompense e iperparametri

Gli override sono dizionari con chiavi puntate. Il dizionario vuoto mantiene
i preset esistenti.

```python
ENV_OVERRIDES = {
    'reward_config.scales.tracking_lin_vel': 1.5,
    'reward_config.scales.tracking_ang_vel': 0.8,
    'reward_config.scales.orientation': -5.0,
    'reward_config.scales.action_rate': -0.01,
    'reward_config.scales.energy': -0.001,
    'reward_config.tracking_sigma': 0.25,
}

TRAINING_OVERRIDES = {
    'algorithm.learning_rate': 3e-4,
    'algorithm.entropy_coef': 0.001,
    'algorithm.gamma': 0.99,
    'algorithm.lam': 0.95,
    'algorithm.clip_param': 0.2,
    'algorithm.num_learning_epochs': 5,
    'algorithm.num_mini_batches': 4,
    'num_steps_per_env': 24,
}
```

`ENV_OVERRIDES` espone termini di ricompensa già implementati nell'ambiente;
non crea nuove funzioni matematiche. Errori di nome o tipo vengono rifiutati
prima di costruire il runner. `SEED`, `MAX_ITERATIONS` e `SAVE_INTERVAL` della
cella hanno precedenza sugli omonimi valori generici di training.

Per esperimenti confrontabili conviene modificare pochi termini per volta,
assegnare un `RUN_NAME` univoco e conservare il riepilogo mostrato prima del
training.

## Artefatti e riproducibilità

Ogni run persistita contiene:

| File | Contenuto |
| --- | --- |
| `model_<numero>.pt` | rete, normalizzatori, ottimizzatore e stato runner |
| `checkpoints/config.json` | configurazione ambiente effettiva |
| `training_config.json` | configurazione RSL-RL effettiva |
| `run_metadata.json` | commit, seed, GPU, versioni e mappe di override |
| `events.out.tfevents.*` | serie temporali per TensorBoard |
| `evaluation_model_<numero>.csv` | metriche per episodio |
| `evaluation_model_<numero>.summary.json` | medie e sorgenti dei config |

Il notebook nel repository viene mantenuto senza output ed execution count:
questo evita metadati GPU incorporati, riduce il file a poche decine di KB e
lo rende visualizzabile da GitHub.

## Diagnostica rapida

| Problema | Intervento |
| --- | --- |
| `nvidia-smi` fallisce | selezionare un runtime GPU e rieseguire il setup |
| CUDA/JAX non vede la GPU | riavviare il runtime dopo l'installazione e rieseguire le celle |
| memoria insufficiente | ridurre `NUM_ENVS` progressivamente |
| ambiente SpotArm assente | verificare `REPO_URL`, `REVISION` e commit mostrato |
| checkpoint sorgente assente | verificare cartella Drive, nome run e numero richiesto |
| override rifiutato | confrontare chiave e tipo con i preset dell'ambiente o RSL-RL |
| evaluation senza modello | attendere un salvataggio completato e la sincronizzazione |
