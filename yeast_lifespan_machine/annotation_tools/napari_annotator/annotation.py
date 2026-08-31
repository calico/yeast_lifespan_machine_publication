import copy
import json
import os

class Annotation(object):
    def __init__(self,
                 scorer = None,
                 experiment_name = None,
                 processor_version = None,
                 image_type = 'TIF',
                 image_path = None,
                 image_name = None,
                 image_interval = None,
                 image_order = 'XYZCT',
                 strain = None,
                 media = None,
                 channel = None,
                 date = None,
                 budding_events = [],
                 segmentation_types = (),
                 segmentation_type = None,
                 category = None,
                 categories = (),
                 annotation_types = (),
                 phenotypes = [],
                 frame_times = [],
                 frame_counts = [],
                 annotation_type = None,
                 catcher_name = None,
                 db_id = None,
                 length = 0,
                 complete = False,
                 rois = None,
                 crop_x=None,
                 crop_y=None,
                 previous_predictions='',
                 previous_annotations=''
                 ):

        self.image_path = image_path
        self.scorer = scorer
        self.experiment_name = experiment_name
        self.processor_version = processor_version
        self.catcher_name = catcher_name
        self.image_type = image_type
        self.image_name = image_name

        if self.image_name is None:
            self.image_name = self._create_image_name()

        self.image_interval = image_interval
        self.image_order = image_order

        self.strain = strain
        self.media = media
        self.channel = channel
        self.date = date

        self.annotation_types = annotation_types
        self.annotation_type = annotation_type
        self.db_id = db_id

        self.budding_events = budding_events
        self.phenotypes = phenotypes
        self.frame_times = frame_times
        self.frame_counts = frame_counts

        self.complete = complete

        self.categories = categories
        self.category = category
        self.segmentation_types = segmentation_types
        self.segmentation_type = segmentation_type
        self.rois = rois

        self.crop_x = crop_x
        self.crop_y = crop_y

        if not budding_events and not phenotypes:
            self.set_length(length)

    def __eq__(self, other):
        if self.__dict__ == other.__dict__:
            return True
        else:
            return False

    def __len__(self):
        return len(self.budding_events)

    def __str__(self):
        return ('image name: {}\n'
                'budding events: {}\n'
                'phenotypes: {}\n'
                'complete: {}').format(self.image_name,
                                       self.budding_events,
                                       self.phenotypes,
                                       self.complete)

    def copy(self):
        new_annotation = copy.deepcopy(self)
        if new_annotation.image_name is None:
            new_annotation.image_name = new_annotation._create_image_name()
        return new_annotation

    def _create_image_name(self):
        if self.image_path is not None:
            return os.path.basename(self.image_path)

    def isEmpty(self):
        if (all(x == '' for x in self.budding_events) and
        all(x == '' for x in self.phenotypes)):
            return True
        else:
            return False

    def set_length(self, n):
        if not self.complete and self.isEmpty():
            self.budding_events = ['' for x in range(n)]
            self.phenotypes = self.budding_events.copy()
        else:
            raise PermissionError("Can't change length.")

    def reset(self):
        if not self.complete:
            self.budding_events = ['' for x in range(len(self))]
            self.phenotypes = self.budding_events.copy()
        else:
            raise PermissionError("Can't reset a complete Annotation.")

    def set_phenotype(self, idx, p):
        if not self.complete:
            if not p.isdigit():
                raise ValueError('Input must be interpretable as a digit.')

            if p not in self.phenotypes[idx]:
                self.phenotypes[idx] += str(p)
        else:
            raise PermissionError(
                    "Can't alter phenotype of a complete Annotation.")

    def set_budding_event(self, idx, event):
        if not self.complete:
            self.budding_events[idx] = event
        else:
            raise PermissionError(
                    "Can't set budding event of a complete Annotation")

    def clear_budding_event(self, idx):
        if not self.complete:
            self.budding_events[idx] = ''
        else:
            raise PermissionError(
                    "Can't clear budding event of a complete Annotation")

    def clear_phenotype(self, idx):
        if not self.complete:
            self.phenotypes[idx] = ''
        else:
            raise PermissionError(
                    "Can't clear phenotype of a complete Annotation.")

    def as_json(self):
        return self.__dict__

    def write_json(self, out_file):
        with open(out_file, 'w') as f:
            json.dump([self.as_json()], f)

    ##
    ## Static methods
    ##

    def write_all_json(annotations, out_file):
        dat = [a.as_json() for a in annotations]
        with open(out_file, 'w') as f:
            json.dump(dat, f)

    def load_annotations_from_file(path):
        ''' Returns a dict of Annotations indexed by image name. '''

        with open(path, "r") as tmp:
            x = json.load(tmp)
            annotations = [Annotation(**a) for a in x]

        return annotations
