import os
import numpy as np
from net.utils import weighted_focal_loss, sens, spec, sens_ovlp, fah_ovlp, fah_epoch, faRate_epoch, score, decay_schedule
from tensorflow.keras import backend as K
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, CSVLogger
from tensorflow.keras.metrics import AUC
from tensorflow.keras.callbacks import LearningRateScheduler


def train_net(config, model, gen_train, gen_val, model_save_path):
    ''' Routine to train the model with the desired configurations.

        Args:
            config: configuration object containing all parameters
            model: Keras Model object
            gen_train: a keras data generator containing the training data
            gen_val: a keras data generator containing the validation data
            model_save_path: path to the folder to save the models' weights
    '''

    K.set_image_data_format('channels_last') 

    model.summary()

    name = config.get_name()

    optimizer = Adam(learning_rate=config.lr, beta_1=0.9, beta_2=0.999, amsgrad=False)
    loss = [weighted_focal_loss]
    auc = AUC(name = 'auc')
    metrics = ['accuracy', sens, spec,sens_ovlp, fah_ovlp, fah_epoch, faRate_epoch, score, auc]

    monitor = 'val_score'
    monitor_mode = 'max'

    early_stopping = False
    patience = 50

    if not os.path.exists(os.path.join(model_save_path, 'Callbacks')):
        os.mkdir(os.path.join(model_save_path, 'Callbacks'))

    if not os.path.exists(os.path.join(model_save_path, 'History')):
        os.mkdir(os.path.join(model_save_path, 'History'))

    if not os.path.exists(os.path.join(model_save_path, 'Weights')):
        os.mkdir(os.path.join(model_save_path, 'Weights'))


    cb_model = os.path.join(model_save_path, 'Callbacks', name + '_{epoch:02d}.h5')
    csv_logger = CSVLogger(os.path.join(model_save_path, 'History', name + '.csv'), append=True)

    model.compile(loss=loss,
                  optimizer=optimizer,
                  metrics=metrics)

    mc = ModelCheckpoint(cb_model,
                         monitor=monitor,
                         verbose=1,
                         save_weights_only=True,
                         save_freq='epoch',
                         save_best_only=False,
                         mode=monitor_mode)


    if early_stopping:
        es = EarlyStopping(monitor=monitor,
                           patience=patience,
                           verbose=1,
                           mode='min')

    lr_sched = LearningRateScheduler(decay_schedule)

    if early_stopping:
        callbacks_list = [mc, es, csv_logger, lr_sched]
    else:
        callbacks_list = [mc, csv_logger, lr_sched]

    # Resume: if per-epoch checkpoints exist from an earlier (timed-out) job, continue after the last one.
    # Only weights are restored (Adam moments restart), the LR schedule follows the epoch index.
    done = sorted(int(f[len(name)+1:-3]) for f in os.listdir(os.path.join(model_save_path, 'Callbacks'))
                  if f.startswith(name + '_') and f.endswith('.h5') and f[len(name)+1:-3].isdigit())
    initial_epoch = done[-1] if done else 0
    if initial_epoch:
        print('Resuming from epoch', initial_epoch)
        model.load_weights(cb_model.format(epoch=initial_epoch))

    if initial_epoch < config.nb_epochs:
        model.fit(gen_train, validation_data=gen_val,
                  epochs=config.nb_epochs,
                  initial_epoch=initial_epoch,
                  callbacks=callbacks_list,
                  shuffle=False,
                  verbose=2,
                  class_weight=config.class_weights)

    # pick the best epoch from the full CSV history (covers resumed runs too)
    import pandas as pd
    hist = pd.read_csv(os.path.join(model_save_path, 'History', name + '.csv')).drop_duplicates('epoch', keep='last')
    best_epoch = int(hist.loc[hist['val_score'].idxmax(), 'epoch']) + 1
    print('Best epoch by val_score:', best_epoch)

    # serialize weights to HDF5
    best_model = model
    best_model.load_weights(cb_model.format(epoch=best_epoch))
    best_model.save_weights(os.path.join(model_save_path, 'Weights', name + ".h5"))

    print("Saved model to disk")


def predict_net(generator, model_weights_path, model):
    ''' Routine to obtain predictions from the trained model with the desired configurations.

    Args:
        generator: a keras data generator containing the data to predict
        model_weights_path: path to the folder containing the models' weights
        model: keras model object

    Returns:
        y_pred: array with the probability of seizure occurences (0 to 1) of each consecutive
                window of the recording.
        y_true: analogous to y_pred, the array contains the label of each segment (0 or 1)
    '''

    K.set_image_data_format('channels_last')

    model.load_weights(model_weights_path)

    y_aux = []
    for j in range(len(generator)):
        _, y = generator[j]
        y_aux.append(y)
    true_labels = np.vstack(y_aux)

    prediction = model.predict(generator, verbose=0)

    y_pred = np.empty(len(prediction), dtype='float32')
    for j in range(len(y_pred)):
        y_pred[j] = prediction[j][1]

    y_true = np.empty(len(true_labels), dtype='uint8')
    for j in range(len(y_true)):
        y_true[j] = true_labels[j][1]

    return y_pred, y_true
