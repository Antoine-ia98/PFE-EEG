# =============================================================================
# PFE - Age cerebral EEG (HBN-EEG)
# PRETRAITEMENT MANUEL d'UN sujet -> lancer avec F5
# -----------------------------------------------------------------------------
# Le script s'arrete 3 fois pour que l'operateur choisisse :
#   1) les mauvais canaux      -> cliquer sur les canaux, puis FERMER la fenetre
#   2) les composantes ICA     -> cliquer sur les composantes, puis FERMER la fenetre
#   3) les mauvaises epochs    -> cliquer sur les epochs, puis FERMER la fenetre
#      (un seuil de 100 uV propose les epochs suspectes, sans rien rejeter seul)
# Ordre (remarques tutrice) : canaux -> ICA -> reference moyenne (CAR) -> epochs
# A la fin : dossier "Pretraitement\S001" cree avec le sujet nettoye.
# Pour le sujet suivant : NUM = 1 puis F5.
# =============================================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne
from mne.preprocessing import ICA

# Figures dans des fenetres separees (indispensable pour cliquer)
try:
    get_ipython().run_line_magic("matplotlib", "qt")
except Exception:
    pass
mne.set_log_level("error")
mne.viz.set_browser_backend("matplotlib")

# -----------------------------------------------------------------------------
# 0. CHOIX DU SUJET
# -----------------------------------------------------------------------------
NUM = 1                          # <- numero du sujet (1 a 100)
SEUIL_UV = 100                           # <- rejet si |amplitude| > 100 uV sur un canal (MADE, Debnath et al. 2020)
VAR_ICA = 0.99                           # <- l'ICA garde assez de composantes pour 99 % de la variance
SUJET = f"S{NUM:03d}"

# dossier du projet = dossier qui contient ce script (Sujets\ et Pretraitement\ a cote)
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
SUJ_DIR = os.path.join(BASE_DIR, "Sujets")
PRE_DIR = os.path.join(BASE_DIR, "Pretraitement")
OUT_DIR = os.path.join(PRE_DIR, SUJET)   # ex : Pretraitement\S001
os.makedirs(OUT_DIR, exist_ok=True)

infos = pd.read_csv(os.path.join(SUJ_DIR, "correspondance_sujets.csv"), sep=";", decimal=",")
info = infos[infos["numero"] == SUJET].iloc[0]
print("=" * 70)
print(f"{SUJET} = {info['participant_id']} | {info['age']:.1f} ans | {info['sex']}")
print("=" * 70)

# -----------------------------------------------------------------------------
# 1. CHARGEMENT
# -----------------------------------------------------------------------------
raw = mne.io.read_raw_eeglab(os.path.join(SUJ_DIR, f"{SUJET}.set"), preload=True)
print(f"[1] Chargement : {len(raw.ch_names)} canaux, {raw.info['sfreq']:.0f} Hz, "
      f"{raw.times[-1]:.0f} s")

# -----------------------------------------------------------------------------
# 2. RETRAIT DES 30 ELECTRODES PERIPHERIQUES (yeux, joues, machoire, nuque)
# -----------------------------------------------------------------------------
# Couronne externe du casque EGI 128 : mauvais contact chez l'enfant et tres
# sensible aux mouvements -> retiree a priori (pipeline MADE, Debnath et al. 2020)
OUTER_RING = ["E1", "E8", "E14", "E17", "E21", "E25", "E32", "E38", "E43", "E44", "E48",
              "E49", "E56", "E63", "E68", "E73", "E81", "E88", "E94", "E99", "E107",
              "E113", "E114", "E119", "E120", "E121", "E125", "E126", "E127", "E128"]
raw.drop_channels([c for c in OUTER_RING if c in raw.ch_names])
print(f"[2] Electrodes peripheriques retirees : {len(raw.ch_names)} canaux restants")

# -----------------------------------------------------------------------------
# 3. FILTRAGE 1-40 Hz + REECHANTILLONNAGE 250 Hz
# -----------------------------------------------------------------------------
raw.filter(l_freq=1.0, h_freq=40.0)      # enleve derives lentes + bruit musculaire / secteur
raw.resample(250)
print("[3] Filtrage 1-40 Hz, reechantillonnage 250 Hz")

# -----------------------------------------------------------------------------
# 4. MAUVAIS CANAUX - CHOIX MANUEL
# -----------------------------------------------------------------------------
print("\n>>> CHOIX DES MAUVAIS CANAUX")
print("    - fenetre 1 (spectre) : une courbe tres au-dessus / en-dessous des autres")
print("      = canal suspect ; cliquer dessus affiche son nom")
print("    - fenetre 2 (signal) : cliquer sur un canal pour le marquer mauvais (gris)")
print("      fleches haut/bas = autres canaux, gauche/droite = temps")
print("    - FERMER la fenetre du signal quand c'est fini\n")
# Aide : canaux plats (ecart-type quasi nul), a marquer mauvais (ex : E67 chez S001)
sig = raw.copy().drop_channels(["Cz"]).get_data().std(axis=1)
plats = [c for c, s in zip([c for c in raw.ch_names if c != "Cz"], sig) if s < 1e-7]
print("    CANAUX PLATS DETECTES (a cliquer) :", plats if plats else "aucun", "\n")
raw.copy().drop_channels(["Cz"]).compute_psd(fmax=40).plot(show=True)   # Cz = reference (plate)
raw.plot(duration=20, n_channels=33, scalings=dict(eeg=100e-6), block=True,
         title=f"{SUJET} - cliquer sur les MAUVAIS CANAUX puis fermer")
plt.close("all")

bads = list(raw.info["bads"])
if bads:
    raw.interpolate_bads(reset_bads=True)    # reconstruits a partir des voisins
print(f"[4] Mauvais canaux choisis et interpoles ({len(bads)}) :", bads)

# -----------------------------------------------------------------------------
# 5. ICA - CHOIX MANUEL DES COMPOSANTES A RETIRER
# -----------------------------------------------------------------------------
# Cz est la reference d'enregistrement (signal plat) -> exclue de l'ICA
picks_ica = [c for c in raw.ch_names if c != "Cz"]
ica = ICA(n_components=VAR_ICA, method="fastica", random_state=42, max_iter=1000)
ica.fit(raw, picks=picks_ica)
n_comp = ica.n_components_
print(f"    ICA : {n_comp} composantes pour {VAR_ICA:.0%} de la variance")

print("\n>>> CHOIX DES COMPOSANTES ICA")
print(f"    - fenetre 1 : cartes des {n_comp} composantes (plusieurs pages)")
print("      yeux = tres fort a l'avant du crane ; muscle = tres localise sur un bord")
print("    - fenetre 2 : leur signal (clignement = pics reguliers)")
print("    - cliquer sur le NOM d'une composante pour la retirer (elle devient grise)")
print("    - FERMER la fenetre du signal quand c'est fini\n")
ica.plot_components(picks=range(min(n_comp, 40)), show=True)   # les 40 premieres = les plus fortes
ica.plot_sources(raw, block=True,
                 title=f"{SUJET} - cliquer sur les composantes a RETIRER puis fermer")
plt.close("all")

ica.apply(raw)
print(f"[5] Composantes retirees ({len(ica.exclude)}) :", ica.exclude)

# -----------------------------------------------------------------------------
# 6. REFERENCE MOYENNE (CAR) - APRES l'ICA
# -----------------------------------------------------------------------------
raw.set_eeg_reference("average")         # Cz (reference, plate) redevient un vrai canal
print(f"[6] Reference moyenne : {len(raw.ch_names)} canaux")

# -----------------------------------------------------------------------------
# 7. PERIODES YEUX FERMES -> EPOCHS DE 2 s
# -----------------------------------------------------------------------------
# Protocole HBN : 5 x [20 s yeux ouverts + 40 s yeux fermes]
ann = raw.annotations
t_close = [a["onset"] for a in ann if a["description"] == "instructed_toCloseEyes"]
t_open = [a["onset"] for a in ann if a["description"] == "instructed_toOpenEyes"]

ep_list = []
for t0 in t_close:
    t1 = min([t for t in t_open if t > t0], default=t0 + 40)
    t1 = min(t1, t0 + 40, raw.times[-1])
    debut = t0 + 2                       # 2 s de transition ignorees
    if t1 - debut >= 2:
        seg = raw.copy().crop(debut, t1)
        ep_list.append(mne.make_fixed_length_epochs(seg, duration=2.0, preload=True))

epochs = mne.concatenate_epochs(ep_list)
n_total = len(epochs)
print(f"[7] {len(ep_list)} blocs yeux fermes -> {n_total} epochs de 2 s")

# -----------------------------------------------------------------------------
# 8. REJET DES EPOCHS - CHOIX MANUEL (aide : proposition auto par seuil)
# -----------------------------------------------------------------------------
# Le seuil ne rejette RIEN : il PROPOSE les epochs ou un canal depasse +/- SEUIL_UV
# (clignement residuel, mouvement de tete, mauvais contact ponctuel)
data = epochs.get_data()                         # (epochs, canaux, temps) en volts
amp_max = np.abs(data).max(axis=(1, 2)) * 1e6    # amplitude max de chaque epoch en uV
proposees = [int(i) for i in np.where(amp_max > SEUIL_UV)[0]]

print("\n>>> CHOIX DES MAUVAISES EPOCHS")
print(f"    EPOCHS PROPOSEES (> {SEUIL_UV} uV) : {proposees if proposees else 'aucune'}")
# canaux qui depassent le plus souvent le seuil -> si un canal domine, il fallait le marquer mauvais
n_dep = (np.abs(data).max(axis=2) * 1e6 > SEUIL_UV).sum(axis=0)
pires = np.argsort(n_dep)[::-1][:5]
print("    Canaux qui depassent le plus (canal : nb d'epochs) :",
      ", ".join(f"{epochs.ch_names[i]} : {n_dep[i]}" for i in pires))
print(f"    Amplitude max par epoch : mediane {np.median(amp_max):.0f} uV, "
      f"max {amp_max.max():.0f} uV")
print("    - le numero de chaque epoch est ecrit en bas de la fenetre")
print("    - cliquer DANS une epoch pour la rejeter (elle devient rouge)")
print("      fleches gauche/droite = epochs suivantes, haut/bas = autres canaux")
print("    - FERMER la fenetre quand c'est fini\n")
epochs.plot(n_epochs=5, n_channels=33, scalings=dict(eeg=100e-6), block=True,
            title=f"{SUJET} - cliquer sur les MAUVAISES EPOCHS puis fermer")
plt.close("all")
epochs.drop_bad()                                # applique les epochs cliquees

# epochs rejetees a la main (numeros d'origine, 0 a n_total-1)
a_rejeter = [i for i, log in enumerate(epochs.drop_log) if len(log) > 0]
print(f"[8] Epochs rejetees a la main ({len(a_rejeter)}) : {a_rejeter}")
print(f"    dont proposees par le seuil : {len(set(a_rejeter) & set(proposees))}/{len(proposees)}")
print(f"    Epochs gardees : {len(epochs)}/{n_total} ({100 * len(epochs) / n_total:.0f} %)")
if len(epochs) < n_total / 2:
    print("    /!\\ Plus de la moitie rejetee : verifier les mauvais canaux de ce sujet")

# -----------------------------------------------------------------------------
# 9. SAUVEGARDE -> Pretraitement\S001\
# -----------------------------------------------------------------------------
epochs.save(os.path.join(OUT_DIR, f"{SUJET}-epo.fif"), overwrite=True)

resume = {
    "numero": SUJET, "participant_id": info["participant_id"], "age": info["age"],
    "sexe": info["sex"], "attention": info["attention"],
    "n_canaux": len(epochs.ch_names),
    "n_canaux_interpoles": len(bads), "canaux_interpoles": " ".join(bads),
    "n_ica_calculees": n_comp, "n_ica_retirees": len(ica.exclude), "ica_retirees": " ".join(map(str, ica.exclude)),
    "seuil_uV": SEUIL_UV, "epochs_rejetees": " ".join(map(str, a_rejeter)),
    "epochs_proposees_auto": " ".join(map(str, proposees)),
    "amp_mediane_uV": round(float(np.median(amp_max)), 1),
    "epochs_total": n_total, "epochs_gardees": len(epochs),
    "pct_gardees": round(100 * len(epochs) / n_total, 1),
}
# resume du sujet dans son dossier
with open(os.path.join(OUT_DIR, f"{SUJET}_resume.txt"), "w", encoding="utf-8") as f:
    for k, v in resume.items():
        f.write(f"{k} : {v}\n")

# journal global de tous les sujets (lisible dans Excel)
journal = os.path.join(PRE_DIR, "journal_pretraitement.csv")
ligne = pd.DataFrame([resume])
if os.path.exists(journal):
    old = pd.read_csv(journal, sep=";", decimal=",")
    ligne = pd.concat([old[old["numero"] != SUJET], ligne]).sort_values("numero")
ligne.to_csv(journal, index=False, sep=";", decimal=",")

print("=" * 70)
print(f"SUJET {NUM} FINI -> {OUT_DIR}")
print(f"Sujet suivant : mettre NUM = {NUM + 1} puis F5")
print("=" * 70)
