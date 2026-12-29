#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

using namespace std;
constexpr int V = 262144;

struct Row {
    vector<float>  x  = vector<float>(V);
    vector<double> lp = vector<double>(V), p = lp;
    vector<int>    top = vector<int>(V);
    double         entropy;

    void read(ifstream & f) {
        if (!f.read((char *) x.data(), V * sizeof(float))) {
            throw runtime_error("short row");
        }
        iota(top.begin(), top.end(), 0);
        for (float z : x) {
            if (!isfinite(z)) {
                throw runtime_error("nonfinite");
            }
        }
        partial_sort(top.begin(), top.begin() + 10, top.end(),
                     [&](int i, int j) { return x[i] == x[j] ? i < j : x[i] > x[j]; });
        double m = x[top[0]], sum = 0;
        for (int j = 0; j < V; ++j) {
            sum += p[j] = exp(lp[j] = x[j] - m);
        }
        double scale = log(sum);
        entropy      = 0;
        for (int j = 0; j < V; ++j) {
            entropy -= (p[j] /= sum) * (lp[j] -= scale);
        }
    }

    void print() {
        cout << "[";
        for (int k = 0; k < 10; ++k) {
            int j = top[k];
            cout << (k ? ",[" : "[") << j << "," << x[j] << "," << p[j] << "]";
        }
        cout << "]";
    }
};

int main(int argc, char ** argv) {
    if (argc != 4) {
        return 2;
    }
    ifstream ref(argv[1], ios::binary), test(argv[2], ios::binary), ids(argv[3]);
    Row      a, b;
    cout << setprecision(17);
    int id;
    while (ids >> id) {
        a.read(ref);
        b.read(test);
        int    s = a.top[0], t = a.top[1], c = b.top[0], rank = 1, above = 0, same = 0;
        double kl = 0, js = 0, tv = 0, mx = 0, mean = 0, ss = 0;
        for (int j = 0; j < V; ++j) {
            double p = a.p[j], q = b.p[j], m = (p + q) / 2, d = double(b.x[j]) - a.x[j];
            kl += p * (a.lp[j] - b.lp[j]);
            if (m > 0) {
                js += (p * a.lp[j] + q * b.lp[j]) / 2 - m * log(m);
            }
            tv += abs(p - q) / 2;
            mx = max(mx, abs(d));
            mean += d / V;
            ss += d * d / V;
            same += memcmp(&a.x[j], &b.x[j], sizeof(float)) == 0;
            rank += a.x[j] > a.x[c];
            above += b.x[j] > b.x[s];
        }
        double gap = double(a.x[s]) - a.x[c];
        cout << "[" << id << "," << a.p.at(id) << "," << b.p.at(id) << "," << double(a.x[s]) - a.x[t] << ","
             << a.p[s] - a.p[t] << "," << rank << "," << a.p[c] << "," << gap << "," << gap + double(b.x[c]) - b.x[s]
             << "," << max(0., kl) << "," << max(0., js) << "," << tv << "," << a.entropy << "," << b.entropy << ","
             << a.lp[id] - b.lp[id] << "," << mx << "," << mean << "," << sqrt(max(0., ss - mean * mean)) << ","
             << (above < 5) << "," << same << ",";
        a.print();
        cout << ",";
        b.print();
        cout << "]\n";
    }
    return !(ids.eof() && ref.peek() == EOF && test.peek() == EOF);
}
