# 🎙️ NeuralSpeech — Embedded Speech Recognition & TinyML Pipeline

> **Un projet de traitement du signal et d'intelligence artificielle embarquée (TinyML) de niveau ING3 (ECE Paris), axé sur l'analyse de la parole en temps réel et l'inférence de réseaux de neurones (CNN) sur microcontrôleur.**

**NeuralSpeech** est un système embarqué de reconnaissance de mots-clés (Keyword Spotting) conçu pour fonctionner de manière autonome sur un microcontrôleur (type Arduino / ESP32). Sans dépendre d'un cloud ou d'une connexion internet, le système capture un flux audio brut, applique un traitement de signal complexe (DSP) pour extraire des coefficients MFCC, puis exécute un classifieur de type **Réseau de Neurones Convolutif (CNN)** pour identifier la voix parmi 3 classes : **`fonton`**, **`hamzeh`**, et **`samira`**.

---

## 🧠 Architecture du Modèle CNN (Inférence FP6)

Le modèle d'inférence (implémenté dans `fp6.txt` / `fp6_cnn_dataset_model.h`) est un réseau convolutif à couches séquentielles, optimisé pour s'exécuter avec de faibles ressources mémoires :

| Couche | Description & Opérations | Dimensions de Sortie (Shape) |
| :--- | :--- | :--- |
| **Input** | Matrice brute de coefficients MFCC standardisés (Z-Score) | `[62 trames x 13 coefficients]` |
| **Convolution 1** | Extraction de motifs temporels via **8 filtres** | `[62, 8]` |
| **Max Pooling 1** | Réduction de la dimension temporelle par 2 | `[31, 8]` |
| **Convolution 2** | Extraction de caractéristiques complexes via **12 filtres** | `[31, 12]` |
| **Max Pooling 2** | Seconde réduction temporelle | `[15, 12]` |
| **Flatten & Dense** | Couche complètement connectée (**32 neurones**) | `[32]` |
| **Softmax** | Distribution de probabilité sur **3 classes** | `[3]` (`fonton`, `hamzeh`, `samira`) |

### Standardisation et Sortie Softmax :
1. **Standardisation (Z-Score)** : Avant l'injection dans le CNN, les 806 caractéristiques d'entrée ($62 \times 13$) sont centrées-réduites grâce aux vecteurs de moyennes (`fp6_cnn_dataset_feature_means`) et d'écarts-types (`fp6_cnn_dataset_feature_stddevs`) pré-calculés.
2. **Stabilité du Softmax** : La fonction d'activation finale applique une exponentiation normalisée après avoir soustrait le logit maximal, évitant ainsi les dépassements de capacité mémoire (overflow) lors des calculs flottants :
   $$P(\text{classe } i) = \frac{e^{\text{logit}_i - \max(\text{logits})}}{\sum_{j} e^{\text{logit}_j - \max(\text{logits})}}$$

---

## ⚙️ Chaîne de Traitement du Signal (DSP Pipeline)

Toute la logique d'acquisition et d'extraction de caractéristiques est orchestrée en temps réel dans `demo.cpp` :

```text
 Audio brut (ADC) ──> Filtre RIF (décimation) ──> Fenêtrage de Hamming ──> FFT ──> Banc de filtres Mel ──> DCT (MFCCs) ──> Inférence CNN

````

---

```text
NeuralSpeech/
├── demo.cpp                     // Code principal : capture audio, DSP, triggers vocaux et physiques
├── fp6_cnn_dataset_model.h      // Modèle CNN exporté en C (poids, biais et logique d'inférence de fp6.txt)
└── README.md                    // Documentation technique
