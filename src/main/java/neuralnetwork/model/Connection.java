package neuralnetwork.model;

import java.util.Objects;

public final class Connection {
    private double weight;
    private final Neuron source;
    private final Neuron destination;

    public Connection(Neuron source, Neuron destination, double weight) {
        this.source = Objects.requireNonNull(source, "source");
        this.destination = Objects.requireNonNull(destination, "destination");
        if (source == destination) {
            throw new IllegalArgumentException("A neuron cannot connect to itself");
        }
        setWeight(weight);
    }

    public double getWeight() {
        return weight;
    }

    public void setWeight(double weight) {
        Values.finite(weight, "weight");
        if (weight < 0.0 || weight > 1.0) {
            throw new IllegalArgumentException("Weight must be between 0 and 1");
        }
        this.weight = weight;
    }

    public Neuron getSource() {
        return source;
    }

    public Neuron getDestination() {
        return destination;
    }
}
