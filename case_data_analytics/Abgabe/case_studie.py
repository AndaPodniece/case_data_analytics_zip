#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
#Daten lagern
artikel = pd.read_csv("case_data_artikelstammdaten.csv")
bestellungen = pd.read_csv("case_data_bestellungen.csv")
#Datenüberblick der  Artikelstammdaten
artikel.info()
artikel.describe()
artikel.head()
#Datenüberblick der Bestelldaten
bestellungen.info()
bestellungen.describe()
artikel["Gewicht"] = (
    artikel["Gewicht"]
    .astype(str)
    .str.replace(",", ".", regex=False)
    .astype(float)
)
artikel.head()

# %%
#Aufgabe 4.1 
#Erstmal wichtige Parameter definieren, anhand Ausschlusskriterienm erfolgen
#Min Größe Direktlagerung [mm]
MIN_L, MIN_B, MIN_H = 200, 200, 50
#MAX Lagereinheit [mm]
MAX_L, MAX_B, MAX_H = 800, 400, 600
#MAX Gewicht je Lagereinheit [kg]
MAX_WEIGHT = 25

def classify_article(row):
    reasons = []
    #Ausschlusskriterien prüfen 
    if row["Länge"]>MAX_L:
        reasons.append("Länge > MAX_L")
    if row["Breite"]>MAX_B:
        reasons.append("Breite > MAX_B")
    if row["Höhe"]>MAX_H:
        reasons.append("Höhe > MAX_H")
    if row["Gewicht"]>MAX_WEIGHT:
        reasons.append("Gewicht > MAX_WEIGHT")
    
    if reasons:
        return pd.Series(["Nicht Systemfähig",  "-", ",".join(reasons)])
    
    #Bestimmung für die Lagerung
    if (row["Länge"] >= MIN_L and 
        row["Breite"] >= MIN_B and
        row["Höhe"] >= MIN_H):
        return pd.Series(["systemfähig", "Direktlagerung", "-"])
    else:
        return pd.Series(["systemfähig","Behälterlagerung", "-"])

#%%
artikel[["systemstatus", "lagerart", "ausschlussgrund"]] = (artikel.apply(classify_article, axis = 1))
# %%
artikel_summary = artikel["systemstatus"].value_counts(normalize=True)*100
lagerart_summary = artikel["lagerart"].value_counts(normalize= True)*100
print("Artikel Zusammenfassung:", artikel_summary)
print("Lagerart Zusammenfassung:", lagerart_summary)
# %%
#Prüfung der Ergebnisse 
artikel.head()
artikel["systemstatus"].value_counts()
artikel["lagerart"].value_counts(dropna=False)
# %%
#Diagramme Erstellen für die Visualisiserung
#1. System Tauglichkeit der Artikel
plt.figure()
artikel_summary.plot(kind="bar")
plt.ylabel("Anteil [%]")
plt.title("Systemtauglichkeit der Artikel")
plt.show()
# %%
#2. Lagerart der Artikel
lagerart_summary.plot(kind="bar")
plt.ylabel("Anteil [%]")
plt.title("Verteilung der Lagearten")
plt.show()
# %%
#3. Ausschlussgründe der nicht systemfähigen Artikel
ausschluss = (
    artikel[artikel["systemstatus"]=="Nicht Systemfähig"]
    ["ausschlussgrund"]
    .value_counts()
)
ausschluss.plot(kind="bar")
plt.ylabel("Anzahl Artikel")
plt.title("Ausschlussgründe der nicht systemfähigen Artikel")
plt.show()
# %%
#Aufgabe 4.2
#Datum und Uhrzeit bei Bestellungen kombinieren, da dies für die spätere Aufgaben relevant ist
#Erstellen einer neuen Spalte "timestamp", wo datum und Uhrzeit beide beinhaltet
#Uhrzeit und Datum in String umwandeln, damit sie kombiniert werden können
bestellungen["timestamp"] = pd.to_datetime(
    bestellungen["Datum"].astype(str) + " " + bestellungen["Uhrzeit"].astype(str),
    format ="mixed",
    dayfirst=True
)
# %%
#Verknüpfen der Bestellungen mit Lagerarten aus Artikelstammdaten
df = bestellungen.merge(
    artikel[["Artikelnummer"
             , "lagerart"
             , "Länge"
             , "Breite"
             , "Höhe"
    ]],
    on="Artikelnummer",
    how="left"
)
#Systempicks
df["systempicks"] = np.where(
    df["lagerart"] == "Direktlagerung",
    df["Anzahl"],
    1
)
#Erzeugen der Zeitdimensionen
df["date"] = df["timestamp"].dt.date
df["hour"] = df["timestamp"].dt.hour
df["weekday"] = df["timestamp"].dt.day_name()


# %%
#Auswertung und Darstellung
#1. Tägliche Systempicks
daily_picks = df.groupby("date")["systempicks"].sum()
plt.figure()
daily_picks.plot()
plt.ylabel("Systempicks/Tag")
plt.title("Tägliche Systempicks")
plt.xticks(rotation=50)
plt.tight_layout()
plt.show()
# %%
#2. direkt vs. Behälterlagerung
daily_picks_lagerart = (
    df.groupby(["date", "lagerart"])["systempicks"]
    .sum()
    .unstack()
)
daily_picks_lagerart.plot()
plt.ylabel("Systempicks/Tag")
plt.title("Systempicks nach Lagerart")
plt.xticks(rotation=50)
plt.tight_layout()
plt.show()
# %%
#3. Stündliche Systempicks
hourly_picks = df.groupby("hour")["systempicks"].sum()
plt.figure()
hourly_picks.plot(kind="bar")
plt.ylabel("Systempicks")
plt.title("Stundenverteilung der Systempicks")
plt.show()
# %%
#4. Wochentag Systempicks
weekday_picks = df.groupby("weekday")["systempicks"].sum()
weekday_picks.plot(kind="bar")
plt.ylabel("Systempicks")
plt.title("Wochentagsverteilung der Systempicks")
plt.show()
# %%
#Aufgabe 4.3
stats = {
    "Minimum": daily_picks.min(), 
    "Median": daily_picks.median(),
    "Q75": daily_picks.quantile(0.75),
    "Maximum": daily_picks.max()
}
stats_df = pd.DataFrame.from_dict(stats, orient="index", columns=["Systempicks/Tag"])
#Stundeleistung Ableiten
leistung_q75 = stats["Q75"]/16
leistung_max = stats["Maximum"]/24

empfohlene_leistung = max(leistung_q75, leistung_max)
print("Empfohlene Systemleistung (Picks/Stunde):", round(empfohlene_leistung,2))
print("Minimum Systempicks/Tag:", stats["Minimum"], "Median Systempicks/Tag:", stats["Median"]," Q75 Systempicks/Tag:", stats["Q75"], "Maximum Systempicks/Tag:", stats["Maximum"])
# %%
#Darstellung 
pd.Series(
    {
        "Q75 / 16 h": leistung_q75,
        "Maximum / 24 h": leistung_max
    }
).plot(kind="bar")
plt.ylabel("Systempicks/Stunde")
plt.title("Ableitung der empfohlenen Systemleistung")
plt.show()
# %%
#Aufgabe 4.4
df["volumen"] =(
    df["Länge"] * df["Breite"] * df["Höhe"] / 1e9 #in m^3 umrechnen
) * df["Anzahl"]
order_volumen = (
    df.groupby("Order-ID")["volumen"]
    .sum()
    .reset_index()
)
#Zuordnung vom OB Typ, ob Paket oder Paletten
order_volumen["OB-Type"] = np.where(
    order_volumen["volumen"]<= 0.432,
    "Paket-OB",
    "Paletten-OB"
)
#Verteilung der Bestellung
ob_distribution = order_volumen["OB-Type"].value_counts(normalize=True)*100
#Darstellung
ob_distribution.plot(kind="bar")
plt.ylabel("Anteil der Bestellungen in [%]")
plt.title("Verteilung der Bestellungen nach OB-Typ")
plt.xticks(rotation=0)
plt.show()

df = df.merge(
    order_volumen[["Order-ID", "OB-Type"]], 
    on="Order-ID",
    how="left"
)
# %%
#Anzahl Positionen je Bestellungen
positions_per_order = df.groupby("Order-ID").size()
#Systempick je Bestellung
systempicks_per_order = df.groupby("Order-ID")["systempicks"].sum()
order_structure = pd.DataFrame({
    "Positionen": positions_per_order,
    "Systempicks": systempicks_per_order
})
order_structure.describe()
# %%
order_structure["Positionen"].plot(kind="hist", bins=30)
plt.xlabel("Anzahl Positionen je Bestellung")
plt.title("Verteilung der Positionen je Bestellung")
plt.show()
order_structure["Systempicks"].plot(kind="hist", bins=30)
plt.xlabel("Anzahl Systempicks je Bestellung")
plt.title("Verteilung der Systempicks je Bestellung")
plt.show()
# %%
picks_by_ob=(
    df.groupby("OB-Type")["systempicks"]
    .sum()
)
# %%
anteile = picks_by_ob / picks_by_ob.sum()
stundenlast_ob = anteile * empfohlene_leistung
stundenlast_ob
# %%
MAX_PICKS_PAKET = 200
MAX_PICKS_PALETTE = 400

stations_paket = np.ceil(stundenlast_ob["Paket-OB"] / MAX_PICKS_PAKET)
stations_palette = np.ceil(stundenlast_ob["Paletten-OB"] / MAX_PICKS_PALETTE)
print("Empfohlene Paket-OB-Stationen:", int(stations_paket))
print("Empfohlene Paletten-OB-Stationen:", int(stations_palette))

# %%
stations_summary = pd.DataFrame({
    "OB-Typ": ["Paket-OB", "Paletten-OB"],
    "Systempicks/h": [
        stundenlast_ob["Paket-OB"],
        stundenlast_ob["Paletten-OB"]
    ],
    "Max. Leistung je Station [Picks/h]": [
        MAX_PICKS_PAKET,
        MAX_PICKS_PALETTE
    ],
    "Empfohlene Stationsanzahl": [
        int(stations_paket),
        int(stations_palette)
    ]
})

stations_summary

# %%
