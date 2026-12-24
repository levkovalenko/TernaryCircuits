from circuit import Circuit, run


def solve(w,d):
    circuit = Circuit()
    outputs = []
    for start in range(0,len(w),d):
        classes = {}
        for j,column in enumerate(w[start:start+d].T.tolist(),1):
            sign = next(filter(bool,column),0)
            if sign:
                key = tuple(a*sign for a in column)
                classes.setdefault(key,[]).append(sign*j)
        sums = [(key,circuit.total(xs)) for key,xs in classes.items()]
        for i in range(d):
            outputs.append(circuit.total(key[i]*x for key,x in sums if key[i]))
    return circuit.check(w,outputs)


if __name__=='__main__':
    run([2,4,8,16],solve)
