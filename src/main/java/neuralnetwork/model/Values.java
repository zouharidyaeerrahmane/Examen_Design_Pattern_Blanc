package neuralnetwork.model;

import java.util.Objects;

final class Values {
    private Values() {
    }

    static void finite(double value, String name) {
        if (!Double.isFinite(value)) {
            throw new IllegalArgumentException(name + " must be finite");
        }
    }

    static void vector(double[] values, String name) {
        Objects.requireNonNull(values, name);
        if (values.length == 0) {
            throw new IllegalArgumentException(name + " must not be empty");
        }
        for (double value : values) {
            finite(value, name);
        }
    }

    static void activation(double[] z, int index) {
        vector(z, "logits");
        Objects.checkIndex(index, z.length);
    }
}
