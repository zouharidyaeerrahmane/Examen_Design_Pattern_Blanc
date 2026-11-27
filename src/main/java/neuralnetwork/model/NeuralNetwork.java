package neuralnetwork.model;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

public final class NeuralNetwork {
    private static final int EPOCHS = 200;
    private static final double LEARNING_RATE = 0.2;

    private final List<Layer> layers = new ArrayList<>();
    private NetworkState state = new ConstructionState();
    private final Set<NetworkObserver> observers = new LinkedHashSet<>();

    public NeuralNetwork() {
    }

    public void addLayer(Layer layer) {
        Objects.requireNonNull(layer, "layer");
        if (!(state instanceof ConstructionState)) {
            throw new IllegalStateException("Layers can only be added during Construction");
        }
        if (!(layer instanceof BaseLayer) && !(layer instanceof LayerDecorator)) {
            throw new IllegalArgumentException("Use a model layer or a layer decorator");
        }
        if (layer.getNeurons().isEmpty()) {
            throw new IllegalArgumentException("A layer must contain neurons");
        }
        Layer base = unwrap(layer);
        if (layers.isEmpty()) {
            if (!(base instanceof InputLayer)) {
                throw new IllegalArgumentException("The first layer must be an InputLayer");
            }
        } else {
            Layer previous = layers.getLast();
            if (base instanceof InputLayer || unwrap(previous) instanceof OutputLayer) {
                throw new IllegalArgumentException("Use Input, Hidden layers, then Output");
            }
            for (Neuron neuron : layer.getNeurons()) {
                if (!neuron.hasConnectionsFrom(previous.getNeurons())) {
                    throw new IllegalArgumentException("Layers must be fully connected with connectTo");
                }
            }
        }
        layers.add(layer);
    }

    public void train(TrainingData data) {
        state.train(this, Objects.requireNonNull(data, "data"));
    }

    public void fit(TrainingData data) {
        train(data);
    }

    public double[] predict(double[] input) {
        return state.predict(this, input);
    }

    public NetworkState getState() {
        return state;
    }

    public List<Layer> getLayers() {
        return List.copyOf(layers);
    }

    public void subscribe(NetworkObserver observer) {
        observers.add(Objects.requireNonNull(observer, "observer"));
    }

    public void unsubscribe(NetworkObserver observer) {
        observers.remove(Objects.requireNonNull(observer, "observer"));
    }

    void changeState(NetworkState state) {
        this.state = Objects.requireNonNull(state, "state");
        notifyObservers();
    }

    void runTraining(TrainingData data) {
        validateArchitecture();
        double[][] inputs = data.getInputs();
        double[][] expected = data.getExpectedOutputs();
        int inputSize = layers.getFirst().getNeurons().size();
        int outputSize = layers.getLast().getNeurons().size();
        if (inputs[0].length != inputSize || expected[0].length != outputSize) {
            throw new IllegalArgumentException("Training dimensions must match the network");
        }
        List<Neuron> outputNeurons = layers.getLast().getNeurons();
        double[] originalBiases = outputNeurons.stream().mapToDouble(Neuron::getBias).toArray();
        NetworkState previousState = state;
        try {
            changeState(new TrainingState());
            double before = meanSquaredError(inputs, expected);
            for (int epoch = 0; epoch < EPOCHS; epoch++) {
                for (int sample = 0; sample < inputs.length; sample++) {
                    double[] actual = forward(inputs[sample], true);
                    for (int j = 0; j < outputSize; j++) {
                        Neuron neuron = outputNeurons.get(j);
                        double error = expected[sample][j] - actual[j];
                        neuron.setBias(neuron.getBias() + LEARNING_RATE * error);
                    }
                }
            }
            double after = meanSquaredError(inputs, expected);
            System.out.printf("[Training] %d exemples ; %d epochs ; taux %.1f%n",
                    data.size(), EPOCHS, LEARNING_RATE);
            System.out.printf("[Training] MSE avant = %.6e ; apres = %.6e%n", before, after);
            changeState(new TrainedState());
        } catch (RuntimeException exception) {
            for (int j = 0; j < outputSize; j++) {
                outputNeurons.get(j).setBias(originalBiases[j]);
            }
            changeState(previousState);
            throw exception;
        }
    }

    double[] forward(double[] input, boolean training) {
        double[] output = input;
        for (Layer layer : layers) {
            output = layer.compute(output, training);
        }
        return output;
    }

    private double meanSquaredError(double[][] inputs, double[][] expected) {
        double sum = 0.0;
        for (int i = 0; i < inputs.length; i++) {
            double[] actual = forward(inputs[i], false);
            for (int j = 0; j < actual.length; j++) {
                double error = expected[i][j] - actual[j];
                sum += error * error;
            }
        }
        double result = sum / (inputs.length * expected[0].length);
        Values.finite(result, "mean squared error");
        return result;
    }

    private void validateArchitecture() {
        if (layers.size() < 2 || !(unwrap(layers.getLast()) instanceof OutputLayer)) {
            throw new IllegalStateException("A network needs Input and Output layers");
        }
        for (int i = 1; i < layers.size(); i++) {
            for (Neuron neuron : layers.get(i).getNeurons()) {
                if (!neuron.hasConnectionsFrom(layers.get(i - 1).getNeurons())) {
                    throw new IllegalStateException("Invalid connections between layers");
                }
            }
        }
    }

    private static Layer unwrap(Layer layer) {
        while (layer instanceof LayerDecorator decorator) {
            layer = decorator.wrapped;
        }
        return layer;
    }

    private void notifyObservers() {
        for (NetworkObserver observer : List.copyOf(observers)) {
            observer.update(this);
        }
    }
}
