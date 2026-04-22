from sklearn.metrics import r2_score
import numpy as np


def evaluate(model, loader):

    model.eval()

    preds = []
    gts = []

    with torch.no_grad():

        for img, label in loader:

            img = img.cuda()

            pred = model(img)

            preds.append(pred.cpu())

            gts.append(label)

    preds = torch.cat(preds).numpy()

    gts = torch.cat(gts).numpy()

    r2 = r2_score(gts, preds)

    print("R2:", r2)