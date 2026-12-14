import time


class PrintElapse():
    ''' Context manager that prints how long its block took. '''
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t0 = time.time_ns()/float(1e6)

    def __exit__(self, *args):
        self.t1 = time.time_ns()/float(1e6)
        print(f'{self.name}: {self.t1-self.t0:.6f} ms')
