class DatasetCatalog(object):
    dataset_attrs = {
        'LISAP_train': {
            'data_root': '../LISAP/Train',
            'ann_file': '../LISAP/Train_annotations.json',
            'split': 'train',
            'weight_file': '../LISAP/weight_data.csv'
        },
        'LISAP_val': {
            'data_root': '../LISAP/Val',
            'ann_file': '../LISAP/Val_annotations.json',
            'split': 'val',
            'weight_file': '../LISAP/weight_data.csv'
        },
        'LISAP_test': {
            'data_root': '../LISAP/Test',
            'ann_file': '../LISAP/Test_annotations.json',
            'split': 'test',
            'weight_file': '../LISAP/weight_data.csv'
        },
        #TODO: 为数据库命名并知名路径
        'cow_train': {
            'data_root': '../dataset/train/images',
            'ann_file': '../dataset/train/annotations.json',
            'split': 'train',
            'measurement_file': '../dataset/measurement_data.csv'
        },
        'cow_val': {
            'data_root': '../dataset/val/images',
            'ann_file': '../dataset/val/annotations.json',
            'split': 'val',
            'measurement_file': '../dataset/measurement_data.csv'
        },
        'cow_test': {
            'data_root': '../dataset/test/images',
            'ann_file': '../dataset/test/annotations.json',
            'split': 'test',
            'measurement_file': '../dataset/measurement_data.csv'
        }
    }

    @staticmethod
    def get(name):
        attrs = DatasetCatalog.dataset_attrs[name]
        return attrs.copy()
