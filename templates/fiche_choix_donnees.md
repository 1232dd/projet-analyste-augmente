# Fiche de choix des données

**Nom :** Zaid Ibtissam
**Domaine :** Télécommunications — analyse du désabonnement des clients (churn)

## Dataset

| | |
| --- | --- |
| Lien | [Iranian Churn — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/563/iranian+churn) |
| Licence | CC BY 4.0 (selon la fiche UCI) |
| Nombre de lignes | 3 150 (vérifié dans `data/Customer Churn.csv`) |
| Colonnes numériques (au moins 3) | `Call Failure`, `Subscription Length`, `Seconds of Use`, `Frequency of use`, `Frequency of SMS`, `Distinct Called Numbers` |
| Colonnes catégorielles (au moins 2) | `Complains`, `Age Group`, `Tariff Plan`, `Status`, `Churn` (catégories codées en nombres) |

## Corpus documentaire

| Document | Lien | Pages |
| --- | --- | --- |
| *Customer Retention and Interoperability Research: Report of Findings* (Ofcom, 2013, `cri_report_final.pdf`) | [PDF Ofcom](https://www.ofcom.org.uk/siteassets/resources/documents/research-and-data/telecoms-research/customer-retention/cri_report_final.pdf?v=334046) | 159 |
| Article, *Optimizing Customer Retention in the Telecom Industry: A Fuzzy-Based Churn Modeling with Usage Data* (`electronics-13-00469-v2.pdf`) | [Article, Electronics 13(3), 469](https://www.mdpi.com/2079-9292/13/3/469) | 13 |
| **Total** | | **172** |

**En quoi le corpus aide à comprendre ou interpréter le dataset (2 lignes) :**
L’article explique le churn télécom et les liens étudiés entre usages et fidélisation ; le rapport Ofcom apporte un contexte sur la fidélisation et l’interopérabilité. Le rapport porte sur le Royaume-Uni et l’article étudie un autre jeu de données : leurs résultats ne doivent donc pas être présentés comme des résultats du dataset iranien.

**Points à vérifier avec l’enseignant :** le CSV local contient 14 colonnes, dont `Age`, tandis que la fiche UCI annonce 13 colonnes. La fiche UCI décrit `Charge Amount` comme une valeur de 0 à 9, mais le CSV contient aussi la valeur 10. Le contrôle trouve 300 lignes entièrement identiques ; sans identifiant client, on ne peut pas savoir si ce sont des doublons d’import ou des clients différents ayant les mêmes valeurs. Confirmer que cette version du fichier est acceptable et comment traiter ces lignes.

## Trois exemples de questions

| Branche | Question |
| --- | --- |
| Documentation | Que signifie la colonne `Tariff Plan` et comment ses valeurs sont-elles codées ? Cite la fiche de données. |
| Analyse | Quel est le taux de désabonnement (`Churn = 1`) dans le dataset ? |
| Visualisation | Compare la durée moyenne d’abonnement (`Subscription Length`) entre les clients désabonnés et non désabonnés. |

---
*Validation de l'enseignant :* ☐ validé · ☐ à revoir — commentaire :
