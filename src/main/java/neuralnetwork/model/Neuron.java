package neuralnetwork.model;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

public final class Neuron {
    private final int index;
    private double bias;
    private ActivationFunction activation;
    private final List<Connection> incoming = new ArrayList<>();

    public Neuron(int index, double bias, ActivationFunction activation) {
        if (index < 0) {
            throw new IllegalArgumentException("Neuron index must be non-negative");
        }
        this.index = index;
        setBias(bias);
        setActivation(activation);
    }

    public int getIndex() {
        return index;
    }

    public double getBias() {
        return bias;
    }

    public void setBias(double bias) {
        Values.finite(bias, "bias");
        this.bias = bias;
    }

    public void setActivation(ActivationFunction activation) {
        this.activation = Objects.requireNonNull(activation, "activation");
    }

    public Connection connectTo(Neuron destination, double weight) {
        Objects.requireNonNull(destination, "destination");
        if (destination.incoming.stream().anyMatch(c -> c.getSource() == this)) {
            throw new IllegalArgumentException("Connection already exists");
        }
        Connection connection = new Connection(this, destination, weight);
        destination.incoming.add(connection);
        return connection;
    }

    public double weightedSum(double[] input) {
        Values.vector(input, "input");
        double sum = bias;
        for (Connection connection : incoming) {
            int sourceIndex = connection.getSource().getIndex();
            Objects.checkIndex(sourceIndex, input.length);
            sum += input[sourceIndex] * connection.getWeight();
        }
        Values.finite(sum, "weighted sum");
        return sum;
    }

    public double activate(double[] z) {
        double result = activation.activate(z, index);
        Values.finite(result, "activation result");
        return result;
    }

    boolean hasConnectionsFrom(List<Neuron> previous) {
        return incoming.size() == previous.size()
                && previous.stream().allMatch(source ->
                    incoming.stream().anyMatch(c -> c.getSource() == source));
    }
}
