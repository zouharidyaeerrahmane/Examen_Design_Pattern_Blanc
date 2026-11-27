# Conception et implémentation d'un réseau de neurones artificiels

**Université Hassan II de Casablanca — ENSET Mohammedia**<br>
**Filière :** GLSID · **Module :** Design Patterns<br>
**Réalisé par :** à compléter · **Encadré par :** à compléter<br>
**Année universitaire :** à compléter

## 1. Introduction

Ce TP applique les Design Patterns à un réseau de neurones orienté objet.
Le projet reprend le diagramme fourni et démontre son fonctionnement sur une
architecture **3–5–2**. Ce README constitue le compte rendu du projet, avec des
extraits du code et des captures réelles du terminal intégré d'IntelliJ IDEA.

## 2. Question 1 — Conception

Le réseau contient une couche d'entrée, des couches cachées et une couche de
sortie. Une couche contient des neurones ; chaque neurone possède un biais,
une activation et des connexions entrantes. Chaque connexion relie une source
à une destination avec un poids compris entre 0 et 1.

Le diagramme initial est conservé sans refonte de sa conception.

> **Diagramme manuscrit : emplacement réservé.** Son image sera intégrée
> lorsqu'elle sera fournie.

| Condition | Pattern ou aspect | Rôle |
|---|---|---|
| a | Strategy | Changer la fonction d'activation d'un neurone |
| b | Adapter | Réutiliser l'ancienne fonction OldReLU |
| c | State | Gérer Construction, Training et Trained |
| d | Observer | Notifier le Dashboard lors des transitions |
| e | Decorator | Ajouter Dropout et Normalization aux couches |
| f | AOP Logging | Journaliser automatiquement les méthodes |
| g | AOP Security | Contrôler l'accès aux opérations sensibles |

`Application`, prévue par le diagramme, délègue à `Main`, qui enchaîne les
scénarios sans menu, sans `Scanner` et sans saisie.

## 3. Question 2 — Implémentation

### 3.1. Technologies et calcul du réseau

- **Java 21**, **Maven 3.9.11** et **AspectJ 1.9.27**.
- Tissage à la compilation avec `aspectj-maven-plugin` **1.17.0**.
- Une seule dépendance applicative : le runtime `aspectjrt`.
- Aucun framework de Machine Learning, de tests, d'application web ou de persistance.

Les classes métier sont dans `neuralnetwork.model` et les aspects dans
`neuralnetwork.aop`.

Chaque neurone calcule `S = somme(Xi × Wi) + b`, puis applique sa stratégie.
Extrait réel de `Neuron.weightedSum` :

```java
double sum = bias;
for (Connection connection : incoming) {
    int sourceIndex = connection.getSource().getIndex();
    Objects.checkIndex(sourceIndex, input.length);
    sum += input[sourceIndex] * connection.getWeight();
}
```

`InputLayer` transmet une copie du vecteur. Les autres couches calculent tous
les logits avant d'appliquer les activations. La propagation est séquentielle :

```java
double[] forward(double[] input, boolean training) {
    double[] output = input;
    for (Layer layer : layers) {
        output = layer.compute(output, training);
    }
    return output;
}
```

Les dimensions, les valeurs finies, les connexions et les poids sont validés.
Les collections exposées sont non modifiables ; `TrainingData` copie ses tableaux.

### 3.2. Strategy et Adapter

`ActivationFunction.activate(double[] z, int index)` définit l'interface commune.
`Neuron.setActivation` permet de remplacer la stratégie sans modifier le neurone.

- **Sigmoid** utilise la formule correcte : `1 / (1 + exp(-x))`.
- **Identity** renvoie la composante sélectionnée.
- **SoftMax** utilise le vecteur complet. Elle soustrait son maximum avant les
  exponentielles pour éviter les débordements.

Extrait réel de `SoftMax.activate` :

```java
double max = Arrays.stream(z).max().orElseThrow();
double sum = 0.0;
for (double value : z) {
    sum += Math.exp(value - max);
}
return Math.exp(z[index] - max) / sum;
```

`ActivationAdapter` réutilise `OldActivation.compute(float)` sans modifier
`OldReLU`. Après contrôle de la plage de conversion, il adapte l'appel :

```java
double result = legacy.compute((float) z[index]);
Values.finite(result, "legacy result");
return result;
```

### 3.3. State, Observer et entraînement

Le réseau commence en **Construction**. `train` délègue à l'état courant ;
`fit` est un alias synchrone de `train`. Les termes « arrêt » et « exécution »
de l'énoncé ne créent donc pas d'autres états.

- **Construction :** ajout de couches autorisé ; prédiction interdite.
- **Training :** prédiction, ajout de couches et entraînement réentrant refusés.
- **Trained :** prédiction et nouvel entraînement autorisés.

Un entraînement valide déclenche **Construction → Training → Trained**.
Le réseau notifie ses observateurs à chaque transition :

```java
void changeState(NetworkState state) {
    this.state = Objects.requireNonNull(state, "state");
    notifyObservers();
}
```

Le Dashboard affiche l'état reçu et compte les notifications. Un ensemble
évite les abonnements dupliqués ; `unsubscribe` arrête les notifications.

L'entraînement reste pédagogique : **200 passes**, taux **0.2**, poids fixes
et ajustement des seuls biais de sortie :

```java
double[] actual = forward(inputs[sample], true);
for (int j = 0; j < outputSize; j++) {
    Neuron neuron = outputNeurons.get(j);
    double error = expected[sample][j] - actual[j];
    neuron.setBias(neuron.getBias() + LEARNING_RATE * error);
}
```

Avec SoftMax en sortie, cette correction correspond au gradient de l'entropie
croisée sur les biais. La MSE affichée sert d'indicateur séparé. Les dimensions
sont contrôlées avant Training ; un échec d'apprentissage restaure les biais
et l'état précédents.

### 3.4. Decorator

`LayerDecorator` conserve l'interface `Layer` et délègue à la couche décorée.
Les décorateurs travaillent sur une copie de ses sorties.

- **DropoutDecorator :** annule certaines composantes uniquement pendant
  l'entraînement et compense les autres par `1 / (1 - rate)`. La graine 42
  rend la démonstration reproductible.
- **NormalizationDecorator :** normalise par la norme L2, avec un calcul
  stable et un traitement du vecteur nul.

Main empile ces deux décorateurs sur la couche cachée.

### 3.5. Aspects Logging et Security

Logging intercepte les méthodes du modèle :

```java
@Around("execution(* neuralnetwork.model..*(..))")
```

Les opérations principales sont visibles en **INFO**. Les appels internes
sont en **FINE**, activé brièvement dans le dernier scénario pour éviter de
saturer la console pendant l'entraînement. Les aspects sont dans un autre
package et ne s'interceptent donc pas eux-mêmes.

Security contrôle l'ajout de couches, `train`, `fit`, `predict`, ainsi que les
appels directs aux méthodes d'entraînement et de prédiction des états.

- Sans rôle : accès refusé.
- **TRAINER :** construction et entraînement autorisés.
- **VIEWER :** prédiction autorisée, seulement si l'état le permet.

Extrait réel de `SecurityAspect` :

```java
private void checkPermission(String operation) {
    if (!operation.equals("predict") && SecurityContext.currentRole() != SecurityContext.Role.TRAINER) {
        throw new SecurityException("TRAINER role required for " + operation);
    }
}
```

Le contrôle précède `joinPoint.proceed()`, sans code de sécurité dans le réseau.
Le contexte de rôle est une simulation en mémoire, pas une authentification
de production.

## 4. Compilation et exécution dans IntelliJ IDEA

Prérequis : **JDK 21** et connexion Internet au premier téléchargement.
Le Maven Wrapper fournit Maven 3.9.11 si Maven n'est pas installé.

Ouvrir le projet dans IntelliJ, puis son terminal intégré (`Alt+F12`) et lancer :

```powershell
.\mvnw.cmd -B -ntp clean package
java -jar target/neural-network-1.0.0.jar
```

Avec Maven installé, `mvn clean package` est équivalent. Le JAR inclut le
runtime AspectJ : aucun `-javaagent` n'est nécessaire. Compiler avec Maven
avant l'exécution permet de conserver le tissage des aspects.

## 5. Question 3 — Tests et validation manuelle

La compilation et l'exécution ont été réalisées dans le **terminal intégré
d'IntelliJ IDEA**, sous Windows, le 27 novembre 2026. Les captures suivantes
sont de véritables captures de ce terminal, cadrées pour rendre la sortie
lisible. Aucun résultat ni log n'a été recomposé.

La validation repose sur la lecture des scénarios de Main : aucun dossier
`src/test`, aucune assertion et aucun framework de tests.

### 5.1. Compilation Java 21 et tissage AspectJ

**Objectif :** vérifier la création du JAR avec les aspects compilés.

**Exécution :**

![Compilation Maven dans le terminal IntelliJ](docs/captures/intellij/compilation.png)

**Résultat :** Maven affiche `BUILD SUCCESS`. Les lignes de tissage montrent
l'application des aspects. `No tests to run` est normal : aucun test automatisé
n'est présent.

### 5.2. Modèle, activations, décorateurs et premiers refus

**Objectif :** vérifier l'architecture et les patterns avant l'entraînement.

**Exécution :**

![Modèle et patterns avant entraînement dans IntelliJ](docs/captures/intellij/01-model-activations.png)

**Résultat :** l'architecture observée est **3 → 5 → 2**. Un même neurone
passe de Sigmoid à Identity, puis à l'Adapter d'OldReLU. La somme pondérée
vaut **2.1** et son activation Sigmoid **0.890903**. SoftMax reste finie sur
des logits élevés, avec une somme égale à 1.

Normalization produit une norme L2 unitaire et conserve le vecteur nul.
Dropout agit seulement en entraînement. State refuse la prédiction en
Construction ; Security refuse l'utilisateur sans rôle et l'entraînement
par VIEWER, même via l'objet State.

### 5.3. Entraînement, Observer et prédiction

**Objectif :** vérifier les transitions, les notifications et la sortie finale.

**Exécution :**

![Entraînement et prédiction dans IntelliJ](docs/captures/intellij/03-training-prediction.png)

**Résultat :** le Dashboard reçoit les états **Training** puis **Trained**,
avec seulement deux notifications malgré son double abonnement. Les opérations
interdites pendant Training sont refusées.

Sur les trois exemples à cible constante, la MSE passe de **9.000000e-02**
à **3.851860e-32**. VIEWER peut ensuite prédire :

```text
Entree : [0.200000, 0.400000, 0.600000]
Sortie predite : [0.800000, 0.200000]
Somme des sorties SoftMax : 1.000000
```

Ces résultats valident l'ajustement des biais sur ce jeu pédagogique, pas une
capacité de généralisation.

### 5.4. Validations, désabonnement et journalisation

**Objectif :** vérifier les refus explicites, le désabonnement et les traces AOP.

**Exécution :**

![Validations et traces AOP dans IntelliJ](docs/captures/intellij/04-validations-logging.png)

**Résultat :** les dimensions incorrectes, les poids hors [0,1], les valeurs
non finies et l'ajout de couches après entraînement sont refusés. Des données
d'entraînement de mauvaise dimension laissent le réseau Trained.

Après désabonnement, un nouvel entraînement ne modifie plus le compteur du
Dashboard. Le niveau FINE montre les appels à `Identity.activate` et aux
validations internes, sans récursion ; le résultat reste **2.0**.

## 6. Question 4 — Améliorations

### 6.1. Builder

**Problème :** créer manuellement les couches, les neurones et toutes leurs
connexions entraîne des répétitions.

**Solution :** `NeuralNetworkBuilder` configure progressivement le réseau et
connecte les couches adjacentes dans `build()`. Il est à usage unique.

Utilisation réelle dans Main :

```java
NeuralNetwork network = new NeuralNetworkBuilder()
        .weight(0.4)
        .bias(0.1)
        .inputLayer(3)
        .hiddenLayer(5, hiddenActivation)
        .decorateLastLayer(layer -> new DropoutDecorator(new NormalizationDecorator(layer), 0.2))
        .outputLayer(2, outputActivation)
        .build();
```

**Intérêt :** la configuration suit l'ordre des couches et évite les boucles
répétées. Le poids est commun aux connexions ; le biais configuré s'applique
aux couches créées ensuite, avec une entrée à biais nul. La capture de la
section 5.2 montre l'architecture effectivement construite.

### 6.2. Simple Factory

**Problème :** la création des activations concrètes, notamment du couple
Adapter/OldReLU, serait répétée.

**Solution :** `ActivationFactory.create` centralise les choix déjà prévus
par le diagramme :

```java
public static ActivationFunction create(ActivationType type) {
    return switch (Objects.requireNonNull(type, "type")) {
        case SIGMOID -> new Sigmoid();
        case IDENTITY -> new Identity();
        case SOFTMAX -> new SoftMax();
        case LEGACY_RELU -> new ActivationAdapter(new OldReLU());
    };
}
```

**Intérêt :** Main choisit une activation sans connaître son assemblage.
Il s'agit d'une **Simple Factory**, et non du pattern GoF Factory Method.
Ses activations sont démontrées dans la capture de la section 5.2.

## 7. Conclusion

Le modèle et les conditions a à g sont implémentés conformément au diagramme.
Builder et Simple Factory simplifient la configuration sans ajouter de
fonctionnalités inutiles. Les exécutions réelles dans IntelliJ confirment les
patterns, les aspects et la prédiction attendue.

L'entraînement reste volontairement limité aux biais de sortie et à un jeu
de démonstration à cible constante. L'image manuscrite et les renseignements
personnels en tête de ce rapport restent à compléter.
