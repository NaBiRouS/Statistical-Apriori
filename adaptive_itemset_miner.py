import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Load the CSV file
df = pd.read_csv("Medicalpremium.csv")

# Identify binary columns 
binary_columns = [col for col in df.columns if df[col].nunique() == 2 and set(df[col].unique()) <= {0, 1}]

# Identify non-binary columns
non_binary_columns = [col for col in df.columns if col not in binary_columns]

# apply one-hot encoding
df = df.drop(columns=['PremiumPrice'])

def one_hot_encoding(bins,labels,column,column_group):
    global df
    df[column_group] = pd.cut(df[column], bins=bins, labels=labels, right=False)

    for label in labels:
        df[label] = (df[column_group] == label).astype(int)

    df = df.drop(columns=[column])
    df = df.drop(columns=[column_group])

# for Age column
bins_age = [0, 30, 50, 70]
labels_age = ['Age=0-30', 'Age=31-50', 'Age=41-70']
one_hot_encoding(bins_age,labels_age,'Age','age_group')

# for Height column
bins_height = [140, 155, 190]
labels_height = ['Height=140-155', 'Height=156-190']
one_hot_encoding(bins_height,labels_height,'Height','height_group')

# for Weight column
bins_weight = [50, 90, 140]
labels_weight = ['Weight=50-90', 'Weight=91-140']
one_hot_encoding(bins_weight,labels_weight,'Weight','weight_group')

# for NumberOfMajorSurgeries column
bins_nbSurgeries = [0, 1, 3]
labels_nbSurgeries = ['NumberOfMajorSurgeries=0-1', 'NumberOfMajorSurgeries=2-3']
one_hot_encoding(bins_nbSurgeries,labels_nbSurgeries,'NumberOfMajorSurgeries','surgeries_group')


# Dictionary for French translations
column_translation = {
    "Age": "Age",
    "Diabetes": "Diabete",
    "BloodPressureProblems": "ProblemesPressionArterielle",
    "AnyTransplants": "Transplantation",
    "AnyChronicDiseases": "MaladiesChroniques",
    "Height": "Taille",
    "Weight": "Poids",
    "KnownAllergies": "AllergiesConnues",
    "HistoryOfCancerInFamily": "CancerFamilial",
    "NumberOfMajorSurgeries": "ChirurgiesMajeures",
    "PremiumPrice": "PrixDeLaPrime"
}

# rename columns
new_column_names = {}
for col in non_binary_columns:
    french_name = column_translation.get(col, col)  # Get translated name
    new_column_names[col] = f"{french_name}"

# Rename binary columns with translations
for col in binary_columns:
    if col in column_translation:
        new_column_names[col] = column_translation[col]

# Apply the new names
df.rename(columns=new_column_names, inplace=True)

# Save the processed data to a new CSV file
df.to_csv("Medicalpremium_binary_fr.csv", index=False)

# Display DataFrame to check the result
print("\nDataFrame :")
print(df)

print("\n🔍 DataFrame Information:")
print(df.info())  # General info about data types and non-null values

print("\n📌 Column Names:")
print(df.columns.tolist())  # List all column names

print("\n📈 Summary Statistics:")
print(df.describe())  # Statistical summary of numerical columns

is_binary = df.map(lambda x: x in [0, 1]).all().all()
print(f"\n✅ All values are 0 or 1 : {is_binary}\n")

data = df.to_numpy(dtype=int).T  


# name the items
column_names = df.columns.tolist()
items = ["A"+str(i) for i ,_ in enumerate(column_names)]

def Calculer_supports_itemsets_candidat_i(itemsets_candidat_i, data, items):
    supports = []
    
    for itemset_candidat in itemsets_candidat_i:
        indexs = [items.index(item) for item in itemset_candidat]
        
        sub_items_de_itemset_candidat = np.all(data[indexs, :], axis=0)
        
        support_de_itemset_candidat = np.mean(sub_items_de_itemset_candidat) # Sup(X) = Freq(X) /│D│

        supports.append(support_de_itemset_candidat)
        
    return supports


def elaguer_ensemble_par_rapport_a_minsup(itemsets_candidat_i, supports_itemsets_candidat_i):
    if len(itemsets_candidat_i) == 0: return itemsets_candidat_i
        
    supports = np.array(supports_itemsets_candidat_i)
    sym_supports = np.concatenate([supports, -supports])  # make it a guassian distribution
    
    # minSup = supports.max() * 0.15
    minSup = np.std(sym_supports) * 0.8
    
    indexes = np.where(supports > minSup)[0].tolist()  # Convert to list
    
    supports_good = supports[supports > minSup]
    print(f"Total supports Values: {len(supports):2} | Values Above MinSup (= {minSup:.4f}): {len(supports_good):2}")
        
    return [itemsets_candidat_i[i] for i in indexes]
    
    
itemsets_candidat_1 = [[item] for item in items]

supports_itemsets_candidat_1 = Calculer_supports_itemsets_candidat_i(itemsets_candidat_1, data, items)

print(f"({1}-itemset) |", end=" ")
itemsets_1 = elaguer_ensemble_par_rapport_a_minsup(itemsets_candidat_1, supports_itemsets_candidat_1)

max_items_dans_itemset = len(items)


itemsets_i = itemsets_1

supports_itemsets_i = Calculer_supports_itemsets_candidat_i(itemsets_i, data, items)

itemsets_ensemble = [itemsets_1]

for L in range(2, max_items_dans_itemset+1): # 2, 3, ..., max_items_dans_itemset(11)
    
    itemsets_candidat_iplus1 = []

    for i, itemset in enumerate(itemsets_i):
        for j in range(i+1, len(itemsets_i)): 
            itemset_autre = itemsets_i[j]
            
            if L == 2 or itemset[: L-2] == itemset_autre[: L-2]:
            
                itemset_candida = itemset + [itemset_autre[-1]]
                
                itemsets_candidat_iplus1.append(itemset_candida)
                
    supports_itemsets_candidat_i = Calculer_supports_itemsets_candidat_i(itemsets_candidat_iplus1, data, items)

    if len(itemsets_candidat_iplus1) == 0: break 
    print(f"({L}-itemset) |", end=" ")
    
    itemsets_iplus1 = elaguer_ensemble_par_rapport_a_minsup(itemsets_candidat_iplus1, supports_itemsets_candidat_i)
    
    itemsets_i = itemsets_iplus1
    
    supports_itemsets_i = Calculer_supports_itemsets_candidat_i(itemsets_i, data, items)
    
    itemsets_ensemble.append(itemsets_i)
    

print()
# generation des règles d’association

def extraire_regles_dassociation_itemset(itemset):
    rules = []
    n = len(itemset)

    for i in range(1, n):  # Antecedent sizes from 1 to n-1
        for j in range(n - i + 1):  # Loop to select subsets
            antecedent = itemset[j:j + i]  # Take `i` elements as antecedent
            consequent = [item for item in itemset if item not in antecedent]  # Remaining items
            
            if antecedent and consequent:  # Ensure both are non-empty
                rules.append([antecedent, consequent])

    return rules


def Calculer_support_itemset(itemset, data, items):
    indexs = [items.index(item) for item in itemset]
    
    sub_items_de_itemset = np.all(data[indexs, :], axis=0)
    
    support_de_itemset = np.mean(sub_items_de_itemset) # Sup(X) = Freq(X) /│D│
        
    return support_de_itemset


def elaguer_ensemble_par_rapport_a_MinConf(regles_dassociation_candidat):
    Confiances = []
    Lifts = []
    
    for regle_dassociation_candidat in regles_dassociation_candidat:
        
        Antecedant = regle_dassociation_candidat[0]
        Consequent = regle_dassociation_candidat[1]
        
        if Calculer_support_itemset(Antecedant, data, items)!=0:
            Confiance = Calculer_support_itemset(Antecedant + Consequent, data, items) / Calculer_support_itemset(Antecedant, data, items)    
            
            if Calculer_support_itemset(Consequent, data, items)!=0:
                Lift = Calculer_support_itemset(Antecedant + Consequent, data, items) / ( Calculer_support_itemset(Antecedant, data, items) * Calculer_support_itemset(Consequent, data, items) )  
        else:
            Confiance = 0
            
        Confiances.append(Confiance)
        Lifts.append(Lift)
        
    Confiances = np.array(Confiances)
    sym_Confiances = np.concatenate([Confiances,-Confiances]) # make it a guassian distribution
    
    # minConf = Confiances.max() * 0.8
    minConf = np.std(sym_Confiances) * 0.8
    
    indexes = np.where(Confiances > minConf)[0].tolist()  # Convert to list
    
    Confiances_good = Confiances[Confiances>minConf]
    print(f"Total Confidence Values: {len(Confiances)} | Values Above MinConf (={minConf:.2f}): {len(Confiances_good)}")
        
    return [regles_dassociation_candidat[i] for i in indexes], list(Confiances_good) , [Lifts[i] for i in indexes]


regles_dassociation_totale = [] 
Confiances_totale, Lifts_totale = [], []

for L in range(1, len(itemsets_ensemble)): # loop over itemset sizes
    regles_dassociation_candidat = []
    
    for j in range(len(itemsets_ensemble[L])): # loop over each itemset
           
        regles_dassociation_candidat += extraire_regles_dassociation_itemset(itemsets_ensemble[L][j])

    if len(regles_dassociation_candidat) == 0: break
    print(f"({L+1}-itemset) |", end=" ")
    
    regles_dassociation, Confiances, Lifts = elaguer_ensemble_par_rapport_a_MinConf(regles_dassociation_candidat)

    regles_dassociation_totale += regles_dassociation
    Confiances_totale += Confiances
    Lifts_totale += Lifts


# proper display of the assocition rules
from tabulate import tabulate

def display_association_rules(regles_dassociation_totale, Confiances_totale, Lifts_totale, column_names, items):
    # Mapping encoded items (A0, A1, ...) to their actual names
    item_mapping = {items[i]: column_names[i] for i in range(len(items))}
    
    # Prepare data rows
    rows = []
    for i, regle in enumerate(regles_dassociation_totale):
        antecedent = ', '.join([item_mapping[item] for item in regle[0]])
        consequent = ', '.join([item_mapping[item] for item in regle[1]])
        lift = round(Lifts_totale[i], 2)
        confidence = round(Confiances_totale[i], 2)
        
        # Add rule in both directions
        rows.append([f"{antecedent} → {consequent}", lift, f"{confidence}"])
        rows.append([f"{consequent} → {antecedent}", lift, f"{confidence}"])
    
    print(tabulate(rows, headers=["Rule", "Lift", "Confidence"], tablefmt="fancy_grid"))

display_association_rules(regles_dassociation_totale, Confiances_totale, Lifts_totale, column_names, items)


# PARTIE VISUALISATION
def plot_support_distribution(supports_itemsets_candidat_1):
    plt.figure(figsize=(8, 5))
    sns.histplot(supports_itemsets_candidat_1, bins=20, color="skyblue", kde=True)
    plt.title("Distribution des Supports")
    plt.xlabel("Support")
    plt.ylabel("Fréquence")
    plt.grid(True)
    plt.show()


def plot_heatmap_correlation(data, items):
    correlation_matrix = np.corrcoef(data)

    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", xticklabels=items, yticklabels=items)
    plt.title("Heatmap des Corrélations entre Items")
    plt.show()


def visualize_itemsets_frequents(itemsets_ensemble):
    num_itemsets_per_size = [len(itemsets) for itemsets in itemsets_ensemble]

    plt.figure(figsize=(8, 5))
    plt.bar(range(1, len(num_itemsets_per_size) + 1), num_itemsets_per_size, color='skyblue')
    plt.xlabel('Itemset Size')
    plt.ylabel('Number of Frequent Itemsets')
    plt.title('Number of Frequent Itemsets by Size')
    plt.grid(True)
    plt.show()


# distribution des supports
plot_support_distribution(supports_itemsets_candidat_1)

# heatmap des associations
plot_heatmap_correlation(data, items)

# itemsets frequents / size
visualize_itemsets_frequents(itemsets_ensemble)
