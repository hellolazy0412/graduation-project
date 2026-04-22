import os
import json
import numpy as np
from sklearn.metrics import r2_score
from dataset.dataset_catalog import DatasetCatalog
import pycocotools.coco as coco
# from .process_result_dict import initial_dict, caculate_mean, draw_stat_fig
# from .process_result_dict import initial_dict



class Evaluator:
    def __init__(self, cfg):
        self.results = []
        args = DatasetCatalog.get(cfg.val.dataset)
        self.coco = coco.COCO(args['ann_file'])
        self.keys = list(self.coco.catToImgs.keys())
        # self.data = initial_dict(self.keys)

        self.result_dir = cfg.result_dir
        os.system('mkdir -p {}'.format(self.result_dir))

    def evaluate(self, output, batch):
        predict_measurements = output['predict_measurements'].detach().cpu().numpy()
        true_measurements = output['true_measurements'].detach().cpu().numpy()
        catids = output['catids'].detach().cpu().numpy()

        img_id = int(batch['img_id'][0])

        # name = self.coco.loadImgs(img_id)[0]['file_name']
        # date = '/'.join(name.split('_')[4:6])

        measurement_dets = []
        for i in range(predict_measurements.shape[0]):

            det = {
                'image_id': img_id,
                'category_id': int(catids[i][0]),

                'predict_height': float(predict_measurements[i][0]),
                'true_height': float(true_measurements[i][0]),

                'predict_slant': float(predict_measurements[i][1]),
                'true_slant': float(true_measurements[i][1]),

                'predict_straight': float(predict_measurements[i][2]),
                'true_straight': float(true_measurements[i][2]),

                'predict_chest': float(predict_measurements[i][3]),
                'true_chest': float(true_measurements[i][3]),

                'predict_belly': float(predict_measurements[i][4]),
                'true_belly': float(true_measurements[i][4]),

                'predict_cross': float(predict_measurements[i][5]),
                'true_cross': float(true_measurements[i][5]),
            }

            measurement_dets.append(det)

        self.results.extend(measurement_dets)

    # def summarize(self):
    #     json.dump(self.results, open(os.path.join(self.result_dir, 'results.json'), 'w'))
    #     self.results = []
    #
    #     global_stat = caculate_mean(self.data)
    #     json.dump(self.data, open(os.path.join(self.result_dir, 'stat_results.json'), 'w'))
    #     json.dump(global_stat, open(os.path.join(self.result_dir, 'global_stat_results.json'), 'w'))
    #
    #     D = json.load(open(os.path.join(self.result_dir, 'stat_results.json'), 'r'))
    #     p = np.array([result['predict'] for PigId, day in D.items() for d, result in day.items()])
    #     t = np.array([result['true'] for PigId, day in D.items() for d, result in day.items()])
    #     mae = np.mean(np.abs(p - t))
    #     mse = np.mean(np.square(p - t))
    #     mape = np.mean(np.abs(p - t) / t)
    #     r2 = r2_score(t, p)
    #     print('MAE:{:.4f} , MSE:{:.4f} , MAPE:{:.4f}, R2:{:.4f}'.format(mae, mse, mape * 100, r2))
    #     fig_stat = {}
    #     for id, data in self.data.items():
    #         fig_stat[id] = draw_stat_fig(data, 'PIG{}'.format(id))
    #     fig_stat['Global'] = draw_stat_fig(global_stat, 'ALL')
    #
    #     self.data = initial_dict(self.keys)
    #
    #     return {'MAE': mae, 'MSE': mse, 'MAPE': mape * 100, 'R2': r2}, fig_stat

    def summarize(self):

        json.dump(
            self.results,
            open(os.path.join(self.result_dir, 'results.json'), 'w')
        )

        results = self.results

        self.results = []

        predict = np.array([
            [
                r['predict_height'],
                r['predict_slant'],
                r['predict_straight'],
                r['predict_chest'],
                r['predict_belly'],
                r['predict_cross']
            ]
            for r in results
        ])

        true = np.array([
            [
                r['true_height'],
                r['true_slant'],
                r['true_straight'],
                r['true_chest'],
                r['true_belly'],
                r['true_cross']
            ]
            for r in results
        ])

        mae = np.mean(np.abs(predict - true), axis=0)

        mse = np.mean(np.square(predict - true), axis=0)

        mape = np.mean(np.abs(predict - true) / true, axis=0)

        r2 = [
            r2_score(true[:, i], predict[:, i])
            for i in range(6)
        ]

        print("====== Measurement Evaluation ======")

        names = [
            "height",
            "slant",
            "straight",
            "chest",
            "belly",
            "cross"
        ]

        for i in range(6):
            print(
                f"{names[i]} -> "
                f"MAE:{mae[i]:.3f} "
                f"MSE:{mse[i]:.3f} "
                f"MAPE:{mape[i] * 100:.2f}% "
                f"R2:{r2[i]:.3f}"
            )

        return {
            "MAE": mae.tolist(),
            "MSE": mse.tolist(),
            "MAPE": (mape * 100).tolist(),
            "R2": r2
        }, None
