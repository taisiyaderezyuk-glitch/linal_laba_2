import numpy as np

class Perceptron:
    def __init__(self, loss_type='cross_entropy', lambda_reg=0.0):
        self.w = None
        self.b = None
        self.loss_type = loss_type
        self.lambda_reg = lambda_reg   # L2 регуляризация

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def forward(self, X):
        return self._sigmoid(X @ self.w + self.b)

    def predict(self, X, threshold=0.5):
        return (self.forward(X) >= threshold).astype(int)

    def _loss_gradients(self, X_batch, y_batch):
        m = X_batch.shape[0]
        y_pred = self.forward(X_batch)
        if self.loss_type == 'cross_entropy':
            # градиенты для кросс-энтропии с сигмоидой
            dw = (X_batch.T @ (y_pred - y_batch)) / m
            db = np.mean(y_pred - y_batch)
        elif self.loss_type == 'hinge':
            f = X_batch @ self.w + self.b
            y_batch_hinge = 2*y_batch - 1
            mask = (y_batch_hinge * f) < 1
            if np.any(mask):
                dw = - (X_batch[mask].T @ y_batch_hinge[mask]) / m
                db = - np.mean(y_batch_hinge[mask])
            else:
                dw = np.zeros_like(self.w)
                db = 0.0
        else:
            raise ValueError("Unknown loss_type")
        # добавить регуляризацию L2
        if self.lambda_reg > 0:
            dw += self.lambda_reg * self.w
        return dw, db

    def fit(self, X_train, y_train, X_val, y_val, epochs=100, lr=0.1, batch_size=32, momentum=0.0, verbose=True):
        n, d = X_train.shape
        # инициализация весов
        self.w = np.random.randn(d) * 0.01
        self.b = 0.0
        self.train_losses, self.val_losses = [], []
        v_w, v_b = 0.0, 0.0

        for epoch in range(epochs):
            # перемешивание данных
            idx = np.random.permutation(n)
            X_shuf, y_shuf = X_train[idx], y_train[idx]

            epoch_loss = 0.0
            for i in range(0, n, batch_size):
                X_batch = X_shuf[i:i+batch_size]
                y_batch = y_shuf[i:i+batch_size]

                dw, db = self._loss_gradients(X_batch, y_batch)

                # обновление с моментом
                v_w = momentum * v_w + lr * dw
                v_b = momentum * v_b + lr * db
                self.w -= v_w
                self.b -= v_b

                # подсчёт loss (кросс-энтропия для мониторинга)
                y_pred_batch = self.forward(X_batch)
                loss = -np.mean(y_batch * np.log(y_pred_batch+1e-8) + (1-y_batch)*np.log(1-y_pred_batch+1e-8))
                epoch_loss += loss * (X_batch.shape[0]/n)

            self.train_losses.append(epoch_loss)
            # валидационный loss
            y_val_pred = self.forward(X_val)
            val_loss = -np.mean(y_val * np.log(y_val_pred+1e-8) + (1-y_val)*np.log(1-y_val_pred+1e-8))
            self.val_losses.append(val_loss)
            if verbose and (epoch+1) % 20 == 0:
                print(f"Epoch {epoch+1}: train loss = {epoch_loss:.4f}, val loss = {val_loss:.4f}")
