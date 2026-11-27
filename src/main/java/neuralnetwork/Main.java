package neuralnetwork;

import java.util.Arrays;
import java.util.Locale;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.Logger;
import neuralnetwork.aop.SecurityContext;
import neuralnetwork.aop.SecurityContext.Role;
import neuralnetwork.model.ActivationFactory;
import neuralnetwork.model.ActivationFunction;
import neuralnetwork.model.ActivationType;
import neuralnetwork.model.Dashboard;
import neuralnetwork.model.DropoutDecorator;
import neuralnetwork.model.HiddenLayer;
import neuralnetwork.model.Identity;
import neuralnetwork.model.InputLayer;
import neuralnetwork.model.Layer;
import neuralnetwork.model.NetworkObserver;
import neuralnetwork.model.NeuralNetwork;
import neuralnetwork.model.NeuralNetworkBuilder;
import neuralnetwork.model.Neuron;
import neuralnetwork.model.NormalizationDecorator;
import neuralnetwork.model.TrainingData;
import neuralnetwork.model.TrainingState;

public final class Main {
    private Main() {
    }

    public static void main(String[] args) {
        Locale.setDefault(Locale.ROOT);
        System.setProperty("java.util.logging.SimpleFormatter.format", "%5$s%n");
        SecurityContext.signIn(Role.TRAINER);
        try {
            NeuralNetwork network = demonstrateConstruction();
            demonstrateActivations();
            demonstrateDecorators();
            double[] input = {0.2, 0.4, 0.6};
            TrainingData data = new TrainingData(
                    new double[][]{input, {0.1, 0.3, 0.5}, {0.3, 0.5, 0.7}},
                    new double[][]{{0.8, 0.2}, {0.8, 0.2}, {0.8, 0.2}});
            demonstrateRestrictions(network, input, data);
            Dashboard dashboard = demonstrateTraining(network, input, data);
            demonstratePrediction(network, input);
            demonstrateUnsubscription(network, data, dashboard);
            demonstrateDetailedLogging();
            System.out.println("\n=== Fin de la demonstration ===");
        } finally {
            SecurityContext.signOut();
        }
    }

    private static NeuralNetwork demonstrateConstruction() {
        heading("1", "Construction - Builder et Simple Factory");
        ActivationFunction hiddenActivation = ActivationFactory.create(ActivationType.SIGMOID);
        ActivationFunction outputActivation = ActivationFactory.create(ActivationType.SOFTMAX);
        NeuralNetwork network = new NeuralNetworkBuilder()
                .weight(0.4)
                .bias(0.1)
                .inputLayer(3)
                .hiddenLayer(5, hiddenActivation)
                .decorateLastLayer(layer -> new DropoutDecorator(new NormalizationDecorator(layer), 0.2))
                .outputLayer(2, outputActivation)
                .build();
        System.out.println("Architecture observee : " + network.getLayers().stream()
                .map(layer -> Integer.toString(layer.getNeurons().size()))
                .reduce((a, b) -> a + " -> " + b).orElseThrow());
        System.out.println("Poids initiaux : 0.4 ; biais hors entree : 0.1");
        System.out.println("Couche cachee : Sigmoid + Normalization + Dropout(0.2)");
        System.out.println("Couche de sortie : SoftMax ; etat : " + network.getState().getName());
        return network;
    }

    private static void demonstrateActivations() {
        heading("2", "Strategy, Adapter et somme ponderee");
        Neuron neuron = new Neuron(0, 0.0, ActivationFactory.create(ActivationType.SIGMOID));
        System.out.printf("Meme neurone, Sigmoid(-2) : %.6f%n", neuron.activate(new double[]{-2}));
        neuron.setActivation(ActivationFactory.create(ActivationType.IDENTITY));
        System.out.printf("Meme neurone, Identity(-2) : %.6f%n", neuron.activate(new double[]{-2}));
        neuron.setActivation(ActivationFactory.create(ActivationType.LEGACY_RELU));
        System.out.printf("Adapter OldReLU(-2) : %.6f ; OldReLU(2) : %.6f%n",
                neuron.activate(new double[]{-2}), neuron.activate(new double[]{2}));
        ActivationFunction softMax = ActivationFactory.create(ActivationType.SOFTMAX);
        double[] logits = {1000, 1001, 1002};
        double[] probabilities = new double[logits.length];
        for (int i = 0; i < probabilities.length; i++) {
            probabilities[i] = softMax.activate(logits, i);
        }
        vector("SoftMax([1000, 1001, 1002])", probabilities);
        System.out.printf("Somme des probabilites : %.6f%n", Arrays.stream(probabilities).sum());
        Neuron first = new Neuron(0, 0.0, new Identity());
        Neuron second = new Neuron(1, 0.0, new Identity());
        Neuron destination = new Neuron(0, 0.1, ActivationFactory.create(ActivationType.SIGMOID));
        first.connectTo(destination, 0.5);
        second.connectTo(destination, 0.25);
        double sum = destination.weightedSum(new double[]{2.0, 4.0});
        System.out.printf("S = 2*0.5 + 4*0.25 + 0.1 = %.6f%n", sum);
        System.out.printf("Sigmoid(S) = %.6f%n", destination.activate(new double[]{sum}));
    }

    private static void demonstrateDecorators() {
        heading("3", "Decorator - enrichissement dynamique des couches");
        InputLayer original = new InputLayer();
        for (int i = 0; i < 5; i++) {
            original.addNeuron(new Neuron(i, 0.0, new Identity()));
        }
        double[] input = {1, 2, 3, 4, 5};
        Layer normalized = new NormalizationDecorator(original);
        Layer dropout = new DropoutDecorator(original, 0.4);
        vector("Couche originale", original.compute(input, false));
        vector("Avec Normalization (norme L2 = 1)", normalized.compute(input, false));
        vector("Avec Dropout, training=true", dropout.compute(input, true));
        vector("Avec Dropout, training=false", dropout.compute(input, false));
        vector("Originale toujours intacte", original.compute(input, false));
        vector("Normalization du vecteur nul", normalized.compute(new double[5], false));
    }

    private static void demonstrateRestrictions(NeuralNetwork network, double[] input, TrainingData data) {
        heading("4", "State et Security - operations refusees");
        refused("prediction en Construction", () -> network.predict(input));
        SecurityContext.signOut();
        refused("utilisateur non authentifie", () -> network.predict(input));
        SecurityContext.signIn(Role.VIEWER);
        refused("fit par VIEWER", () -> network.fit(data));
        refused("appel direct de State.train par VIEWER", () -> network.getState().train(network, data));
        SecurityContext.signIn(Role.TRAINER);
        System.out.println("Retour au role TRAINER : fit sera autorise dans le scenario suivant.");
    }

    private static Dashboard demonstrateTraining(NeuralNetwork network, double[] input, TrainingData data) {
        heading("5", "Entrainement, transitions State et notifications Observer");
        Dashboard dashboard = new Dashboard();
        network.subscribe(dashboard);
        network.subscribe(dashboard);
        NetworkObserver trainingMonitor = observed -> {
            if (observed.getState() instanceof TrainingState) {
                refused("prediction pendant Training", () -> observed.predict(input));
                refused("entrainement deja en cours", () -> observed.train(data));
                refused("ajout de couche pendant Training", () -> observed.addLayer(new HiddenLayer()));
            }
        };
        network.subscribe(trainingMonitor);
        System.out.println("fit(data) est un alias de train(data).");
        System.out.println("Apprentissage : correction des biais de sortie, poids fixes.");
        network.fit(data);
        network.unsubscribe(trainingMonitor);
        dashboard.displayStatistics();
        System.out.println("Double abonnement du Dashboard : seulement 2 notifications.");
        return dashboard;
    }

    private static void demonstratePrediction(NeuralNetwork network, double[] input) {
        heading("6", "Prediction finale et validations");
        SecurityContext.signIn(Role.VIEWER);
        System.out.println("Prediction autorisee pour VIEWER apres entrainement.");
        vector("Entree", input);
        double[] output = network.predict(input);
        vector("Sortie predite", output);
        System.out.println("Cible pedagogique : [0.800000, 0.200000]");
        System.out.printf("Somme des sorties SoftMax : %.6f%n", Arrays.stream(output).sum());
        refused("dimension d'entree incorrecte", () -> network.predict(new double[]{1.0}));
        SecurityContext.signIn(Role.TRAINER);
        refused("ajout de couche apres entrainement", () -> network.addLayer(new HiddenLayer()));
        refused("poids hors [0,1]", () -> new NeuralNetworkBuilder().weight(1.2));
        refused("entree non finie", () -> network.predict(new double[]{Double.NaN, 0.4, 0.6}));
        refused("dimensions d'entrainement incorrectes", () -> network.train(
                new TrainingData(new double[][]{{1, 2}}, new double[][]{{0.8, 0.2}})));
        System.out.println("Apres refus des donnees invalides : " + network.getState().getName());
    }

    private static void demonstrateUnsubscription(NeuralNetwork network, TrainingData data, Dashboard dashboard) {
        heading("7", "Desabonnement Observer et nouvel entrainement");
        network.unsubscribe(dashboard);
        System.out.println("Dashboard desabonne : aucune nouvelle notification attendue.");
        network.train(data);
        dashboard.displayStatistics();
        System.out.println("Le compteur reste a 2 ; le reseau est de nouveau Trained.");
    }

    private static void demonstrateDetailedLogging() {
        heading("8", "Logging AOP - detail des methodes internes");
        Logger logger = Logger.getLogger("neuralnetwork.aop.LoggingAspect");
        logger.setLevel(Level.FINE);
        Handler[] handlers = Logger.getLogger("").getHandlers();
        for (Handler handler : handlers) {
            handler.setLevel(Level.FINE);
        }
        System.out.println("Niveau FINE active pour cet appel : Identity.activate et validations.");
        double result = new Identity().activate(new double[]{2.0}, 0);
        System.out.printf("Resultat reel : %.1f%n", result);
        logger.setLevel(Level.INFO);
        for (Handler handler : handlers) {
            handler.setLevel(Level.INFO);
        }
        System.out.println("Les aspects sont hors du pointcut du modele : aucune recursion.");
    }

    private static void refused(String label, Runnable operation) {
        try {
            operation.run();
            System.out.println("A VERIFIER - operation non refusee : " + label);
        } catch (IllegalStateException | IllegalArgumentException | SecurityException exception) {
            System.out.printf("Refus attendu [%s]%n  -> %s%n", label, exception.getMessage());
        }
    }

    private static void vector(String label, double[] values) {
        System.out.println(label + " : " + Arrays.toString(
                Arrays.stream(values).mapToObj(value -> String.format("%.6f", value)).toArray()));
    }

    private static void heading(String number, String title) {
        System.out.printf("%n=== %s. %s ===%n", number, title);
    }
}
