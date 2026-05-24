from experiments_mandatory import basic_experiment, learning_rate_experiment, batch_size_experiment, init_experiment
from experiments_optional import (synthetic_data_experiment, hinge_vs_crossentropy,
                                  l2_regularization_experiment, metrics_and_error_analysis,
                                  momentum_experiment, cross_validation_hyperparams)

if __name__ == "__main__":
    print(" ОБЯЗАТЕЛЬНАЯ ЧАСТЬ ")
    basic_experiment()
    learning_rate_experiment()
    batch_size_experiment()
    init_experiment()

    print("\n\n ДОПОЛНИТЕЛЬНЫЕ ЗАДАНИЯ ")
    synthetic_data_experiment()
    hinge_vs_crossentropy()
    l2_regularization_experiment()
    metrics_and_error_analysis()
    momentum_experiment()
    cross_validation_hyperparams()
    