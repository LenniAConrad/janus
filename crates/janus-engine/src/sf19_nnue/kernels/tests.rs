//! Signed-bias boundaries and cancellation in the SF19 dense pipeline.

use super::super::{FC0_WEIGHT_COUNT, FC1_WEIGHT_COUNT, FC2_OUTPUTS, FC2_WEIGHT_COUNT};
use super::*;

/// Used for building correctly shaped tensors whose affine outputs initially vanish.
fn zero_stack() -> Sf19LayerStack {
    Sf19LayerStack {
        fc0_biases: vec![0; FC0_OUTPUTS],
        fc0_weights: vec![0; FC0_WEIGHT_COUNT],
        fc1_biases: vec![0; FC1_OUTPUTS],
        fc1_weights: vec![0; FC1_WEIGHT_COUNT],
        fc2_biases: vec![0; FC2_OUTPUTS],
        fc2_weights: vec![0; FC2_WEIGHT_COUNT],
    }
}

/// Used for applying the specification's pre-output-scale division in a wider oracle.
fn scaled(forward: i64) -> i64 {
    ((i128::from(forward) * 600 * 16) / (128 * 64 * 2)) as i64
}

#[test]
fn first_affine_preserves_signed_bias_limits_before_activation() {
    for (bias, weight, activated) in [(i32::MAX, 127, 254), (i32::MIN, -128_i8, 127)] {
        let mut stack = zero_stack();
        stack.fc0_biases[0] = bias;
        stack.fc0_weights[..TRANSFORMED_DIMENSIONS].fill(weight as u8);
        stack.fc2_weights[0] = 1;
        stack.fc2_weights[L2] = 1;
        let input = [127; TRANSFORMED_DIMENSIONS];
        assert_eq!(sf19_propagate(&stack, &input), scaled(activated));
    }
}

#[test]
fn second_affine_preserves_signed_bias_limits_before_activation() {
    for (bias, weight, activated) in [(i32::MAX, 127, 254), (i32::MIN, -128_i8, 127)] {
        let mut stack = zero_stack();
        stack.fc0_biases[0] = 1 << 20;
        stack.fc1_biases[0] = bias;
        stack.fc1_weights[0] = weight as u8;
        stack.fc2_weights[FC1_INPUT_DIMENSIONS] = 1;
        stack.fc2_weights[FC1_INPUT_DIMENSIONS + L3] = 1;
        assert_eq!(
            sf19_propagate(&stack, &[0; TRANSFORMED_DIMENSIONS]),
            scaled(activated)
        );
    }
}

#[test]
fn final_affine_retains_overflowing_prefix_until_cancellation() {
    for (bias, first, second, delta) in
        [(i32::MAX, 127_i8, -128_i8, -127), (i32::MIN, -127, 127, 0)]
    {
        let mut stack = zero_stack();
        stack.fc0_biases[..2].fill(1 << 20);
        stack.fc2_biases[0] = bias;
        stack.fc2_weights[0] = first as u8;
        stack.fc2_weights[1] = second as u8;
        assert_eq!(
            sf19_propagate(&stack, &[0; TRANSFORMED_DIMENSIONS]),
            scaled(i64::from(bias) + delta)
        );
    }
}

#[test]
fn skip_subtraction_keeps_both_signed_extremes() {
    for (left, right) in [(i32::MAX, i32::MIN), (i32::MIN, i32::MAX)] {
        let mut stack = zero_stack();
        stack.fc0_biases[FC0_OUTPUTS - 2] = left;
        stack.fc0_biases[FC0_OUTPUTS - 1] = right;
        assert_eq!(
            sf19_propagate(&stack, &[0; TRANSFORMED_DIMENSIONS]),
            scaled(i64::from(left) - i64::from(right))
        );
    }
}

#[test]
fn scaled_output_keeps_magnitude_until_the_callers_output_division() {
    for bias in [i32::MAX, i32::MIN] {
        let mut stack = zero_stack();
        stack.fc0_biases[FC0_OUTPUTS - 2] = bias;
        stack.fc2_biases[0] = bias;
        assert_eq!(
            sf19_propagate(&stack, &[0; TRANSFORMED_DIMENSIONS]),
            scaled(2 * i64::from(bias))
        );
    }
}
