"""
模型训练模块 - 机器学习 + 深度学习统一训练接口
"""
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, BaggingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler


# ════════════════════════════════════════════════════════════
#  机器学习模型
# ════════════════════════════════════════════════════════════

def train_ml(model_key, X_train, y_train, X_val, y_val, X_test, y_test,
             use_features=True, hp=None, progress_cb=None):
    """
    统一 ML 训练接口
    返回: (model, history_dict, test_accuracy, elapsed_seconds)
    """
    if hp is None:
        hp = {}

    # 合并训练集和验证集
    X_tr = np.vstack([X_train, X_val])
    y_tr = np.concatenate([y_train, y_val])

    if progress_cb:
        progress_cb(0.5, f"训练 {model_key}...")

    t0 = time.time()

    if model_key == 'random_forest':
        model = RandomForestClassifier(
            n_estimators=hp.get('rf_n_trees', 50),
            max_leaf_nodes=hp.get('rf_max_split', 30),
            min_samples_leaf=hp.get('rf_min_leaf', 2),
            max_features='sqrt',
            oob_score=True,
            random_state=42,
            n_jobs=-1
        )
    elif model_key == 'SVM':
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_test = scaler.transform(X_test)
        base_svm = SVC(
            kernel=hp.get('svm_kernel', 'rbf'),
            C=hp.get('svm_C', 10),
            gamma='scale',
            random_state=42,
            probability=True
        )
        model = OneVsRestClassifier(base_svm)
    elif model_key == 'KNN':
        model = KNeighborsClassifier(
            n_neighbors=hp.get('knn_K', 5),
            metric=hp.get('knn_dist', 'euclidean'),
            weights=hp.get('knn_weight', 'distance'),
            n_jobs=-1
        )
    elif model_key == 'decision_tree':
        model = DecisionTreeClassifier(
            max_leaf_nodes=hp.get('dt_max_split', 50),
            min_samples_leaf=hp.get('dt_min_leaf', 3),
            min_samples_split=10,
            criterion='gini',
            random_state=42
        )
    elif model_key == 'naive_bayes':
        model = GaussianNB()
    elif model_key == 'gradient_boosting':
        base_tree = DecisionTreeClassifier(max_leaf_nodes=20, min_samples_leaf=3)
        model = BaggingClassifier(
            estimator=base_tree,
            n_estimators=hp.get('ens_cycles', 100),
            random_state=42,
            n_jobs=-1
        )
    else:
        raise ValueError(f"未知 ML 模型: {model_key}")

    model.fit(X_tr, y_tr)
    elapsed = time.time() - t0

    y_pred = model.predict(X_test)
    accuracy = np.mean(y_pred == y_test)

    if progress_cb:
        progress_cb(0.9, f"{model_key} 训练完成")

    return model, None, accuracy, elapsed


# ════════════════════════════════════════════════════════════
#  深度学习模型
# ════════════════════════════════════════════════════════════

def _build_1d_cnn(input_shape, num_classes, hidden_size=128, num_layers=3):
    from tensorflow import keras
    from tensorflow.keras import layers
    model = keras.Sequential(name='1D_CNN')
    model.add(layers.Input(shape=input_shape))
    for i in range(num_layers):
        filters = hidden_size * (2 ** min(i, 3))
        model.add(layers.Conv1D(filters, kernel_size=min(20, 3 + i * 2),
                                strides=2 if i > 0 else 8, padding='same'))
        model.add(layers.BatchNormalization())
        model.add(layers.ReLU())
    model.add(layers.GlobalAveragePooling1D())
    model.add(layers.Dense(100, activation='relu'))
    model.add(layers.Dense(num_classes, activation='softmax'))
    return model


def _build_lstm(input_shape, num_classes, hidden_size=128, num_layers=1):
    from tensorflow import keras
    from tensorflow.keras import layers
    model = keras.Sequential(name='LSTM')
    model.add(layers.Input(shape=input_shape))
    for i in range(num_layers):
        return_seq = (i < num_layers - 1)
        model.add(layers.LSTM(hidden_size, return_sequences=return_seq))
    model.add(layers.Dense(num_classes, activation='softmax'))
    return model


def _build_gru(input_shape, num_classes, hidden_size=128, num_layers=1):
    from tensorflow import keras
    from tensorflow.keras import layers
    model = keras.Sequential(name='GRU')
    model.add(layers.Input(shape=input_shape))
    for i in range(num_layers):
        return_seq = (i < num_layers - 1)
        model.add(layers.GRU(hidden_size, return_sequences=return_seq))
    model.add(layers.Dense(num_classes, activation='softmax'))
    return model


def _build_bilstm(input_shape, num_classes, hidden_size=128, num_layers=1):
    from tensorflow import keras
    from tensorflow.keras import layers
    model = keras.Sequential(name='BiLSTM')
    model.add(layers.Input(shape=input_shape))
    for i in range(num_layers):
        return_seq = (i < num_layers - 1)
        model.add(layers.Bidirectional(layers.LSTM(hidden_size, return_sequences=return_seq)))
    model.add(layers.Dense(num_classes, activation='softmax'))
    return model


def train_dl(model_key, X_train, y_train, X_val, y_val, X_test, y_test,
             num_classes, hp=None, progress_cb=None):
    """
    统一 DL 训练接口
    返回: (model, history_dict, test_accuracy, elapsed_seconds)
    """
    from tensorflow import keras

    if hp is None:
        hp = {}

    hidden_size = hp.get('hidden_size', 128)
    num_layers = hp.get('num_layers', 3 if model_key == '1D_CNN' else 1)
    lr = hp.get('lr', 0.01)
    lr_drop = hp.get('lr_drop', 0.5)
    lr_period = hp.get('lr_period', 10)
    patience = hp.get('patience', 10)
    epochs = hp.get('epochs', 20)
    batch_size = hp.get('batch_size', 64)

    # 标签转 0-based
    y_train_0 = y_train.astype(int) - 1
    y_val_0 = y_val.astype(int) - 1
    y_test_0 = y_test.astype(int) - 1

    # 准备输入
    if X_train.ndim == 2:
        X_train_in = X_train[..., np.newaxis]
        X_val_in = X_val[..., np.newaxis]
        X_test_in = X_test[..., np.newaxis]
    else:
        X_train_in = X_train
        X_val_in = X_val
        X_test_in = X_test

    input_shape = X_train_in.shape[1:]

    if progress_cb:
        progress_cb(0.2, f"构建 {model_key} 模型...")

    # 构建模型
    builders = {
        '1D_CNN': _build_1d_cnn,
        'LSTM': _build_lstm,
        'GRU': _build_gru,
        'BiLSTM': _build_bilstm,
    }

    if model_key in builders:
        model = builders[model_key](input_shape, num_classes, hidden_size, num_layers)
    else:
        raise ValueError(f"未知 DL 模型: {model_key}")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy', patience=patience,
            restore_best_weights=True
        ),
        keras.callbacks.LearningRateScheduler(
            lambda ep: lr * (lr_drop ** (ep // lr_period))
        ),
    ]

    if progress_cb:
        progress_cb(0.25, "开始训练...")

    t0 = time.time()
    history = model.fit(
        X_train_in, y_train_0,
        validation_data=(X_val_in, y_val_0),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0
    )
    elapsed = time.time() - t0

    if progress_cb:
        progress_cb(0.85, "评估模型...")

    test_loss, test_acc = model.evaluate(X_test_in, y_test_0, verbose=0)

    hist = {k: v for k, v in history.history.items()}
    if 'accuracy' in hist:
        hist['acc'] = hist['accuracy']
    if 'val_accuracy' in hist:
        hist['val_acc'] = hist['val_accuracy']

    return model, hist, test_acc, elapsed
