# Training SpotArm con RSL-RL su Google Colab

Questa guida descrive il workflow del notebook configurabile
[`spot_rsl_rl_colab_v3.ipynb`](spot_rsl_rl_colab_v3.ipynb), destinato al
training di `SpotArmFlatTerrainJoystick` e `SpotFlatTerrainJoystick` su GPU
Colab. Il notebook e gli entry point in `learning/` sono la fonte di verità;
la guida va aggiornata quando cambiano celle, flag o struttura delle run.
Il precedente [`v2`](spot_rsl_rl_colab_v2.ipynb) resta disponibile come
riferimento senza i form dedicati a reset e domain randomization.

## Prerequisiti

- il branch `spotarm-reward-upgrade` deve essere pubblicato nel fork indicato da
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
3. **Campagna:** definisce run, checkpoint sorgente e budget; i form successivi
   espongono reward aggiuntive, reset e domain randomization con descrizioni.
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

Il notebook espone tutti i parametri regolabili esistenti in dizionari per
categoria. Ogni voce vale inizialmente `None`: questo significa che il trainer
usa il valore del preset indicato nel commento. Soltanto le voci modificate
vengono convertite nelle chiavi puntate accettate dalla CLI.

Nel `v3`, le nuove reward e gli intervalli di randomizzazione dispongono di una
checkbox per parametro. Il valore scritto accanto viene inoltrato soltanto se
la relativa casella è selezionata. `ENABLE_RANDOM_RESET` ed
`ENABLE_DOMAIN_RANDOMIZATION` controllano indipendentemente i due meccanismi.

```python
REWARD_SCALE_OVERRIDES = {
    'tracking_lin_vel': 2.0,  # override attivo
    'tracking_ang_vel': None, # mantiene 0.8
    # ...tutte le altre componenti sono già elencate nel notebook.
}

ALGORITHM_OVERRIDES = {
    'learning_rate': 1e-4,
    'gamma': None,
    # ...
}
```

Le categorie disponibili sono:

| Gruppo | Parametri |
| --- | --- |
| Reward | 16 scale, `tracking_sigma`, `max_foot_height` |
| Osservazioni | rumore su giunti, giroscopio, gravità e piedi |
| Comandi | intervalli di velocità lineare e yaw |
| Perturbazioni | abilitazione, intensità, durata e intervallo dei kick |
| Reset | abilitazione, posizione XY, yaw e velocità iniziali della base |
| Domain randomization | abilitazione e intervalli di attrito, inerzia, COM, masse e posa nominale |
| Ambiente | timestep, episodio, PD, termination, action repeat/scale, history e limite articolare soft |
| Ambiente avanzato | `naconmax` e `njmax` |
| Policy | rumore iniziale, layer actor/critic e attivazione |
| PPO | loss, clipping, entropy, epoch, minibatch, learning rate, schedule, GAE e gradient clipping |
| Runner | passi per ambiente e normalizzazione empirica |

Le componenti di reward già implementate sono:

| Nome TensorBoard | Significato | Peso preset |
| --- | --- | ---: |
| `reward/tracking_lin_vel` | tracking della velocità lineare XY | 1.5 |
| `reward/tracking_ang_vel` | tracking della velocità yaw | 0.8 |
| `reward/lin_vel_z` | penalità velocità verticale | -2.0 |
| `reward/ang_vel_xy` | penalità velocità angolare roll/pitch | -0.05 |
| `reward/orientation` | penalità inclinazione del torso | -5.0 |
| `reward/termination` | penalità caduta anticipata | -1.0 |
| `reward/posture` | mantenimento morbido della postura nominale, sempre attivo | 0.5 |
| `reward/stand_still` | ritorno alla posa nominale a comando nullo | -1.0 |
| `reward/dof_pos_limits` | superamento dei limiti articolari soft | -1.0 |
| `reward/torques` | penalità sulle coppie | -0.0002 |
| `reward/action_rate` | regolarità temporale delle azioni | -0.01 |
| `reward/energy` | penalità del consumo meccanico | -0.001 |
| `reward/feet_slip` | scivolamento dei piedi in contatto | -0.1 |
| `reward/feet_clearance` | clearance durante il movimento | -2.0 |
| `reward/feet_height` | errore del picco in swing | -0.1 |
| `reward/feet_air_time` | durata della fase aerea | 0.1 |

Queste metriche sono inoltrate a TensorBoard e rappresentano il contributo
dopo l'applicazione del peso. Il preset usa inoltre reset casuali di posizione,
yaw e velocità della base; il trainer applica automaticamente il domain
randomizer registrato per Spot e SpotArm.

Gli intervalli devono contenere due numeri finiti con minimo non maggiore del
massimo. Attriti e fattori di scala non possono diventare negativi o nulli; la
configurazione viene inoltre rifiutata se potrebbe produrre una massa del torso
non positiva.

`IMPL` seleziona esplicitamente `jax` o `warp` sia per training sia per
evaluation. `SEED`, `MAX_ITERATIONS` e `SAVE_INTERVAL` restano campi dedicati.
I campi RSL-RL interni che selezionano classi, checkpoint e resume non sono
esposti come override, perché vengono gestiti dal workflow.

Cambiare `history_len`, `actor_hidden_dims` o `critic_hidden_dims` rende in
genere incompatibile un checkpoint preesistente. Timestep, `action_repeat`,
`naconmax` e `njmax` modificano la compilazione JAX e possono influire su
prestazioni, memoria e dinamica.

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
