package neuralnetwork.model;

import java.util.Objects;

public final class ActivationAdapter implements ActivationFunction {
    private final OldActivation legacy;

    public ActivationAdapter(OldActivation legacy) {
        this.legacy = Objects.requireNonNull(legacy, "legacy");
    }

    @Override
    public double activate(double[] z, int index) {
        Values.activation(z, index);
        if (Math.abs(z[index]) > Float.MAX_VALUE) {
            throw new IllegalArgumentException("Legacy activation requires a float-range value");
        }
        double result = legacy.compute((float) z[index]);
        Values.finite(result, "legacy result");
        return result;
    }
}
