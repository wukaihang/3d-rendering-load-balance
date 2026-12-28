#include "geometry.hpp"
int main(int argc, char** argv) {
    int totalCases = 0, totalFrames = 0;
    for (int i = 1; i < argc; ++i) {
        const string file(argv[i]);
        ifstream cases(file);
        string name;
        int zoom, length;
        require(bool(cases), file);
        while (cases >> name >> zoom >> length) {
            auto rows = trace(file.substr(0, file.rfind(".cases.txt")) + ".trace.csv", name, "W6", length);
            require((zoom == 1 || zoom == 4) && rows.size() == 180 && rows[0].action == "new_view", name);
            for (const auto& r: rows)
                require(isfinite(r.az) && isfinite(r.el) && isfinite(r.frac) && dot3(r.n, r.n)>0, name);
            totalCases++;
            totalFrames += rows.size();
        }
        require(cases.eof(), file);
    }
    require(totalCases==121 && totalFrames==21780, "incomplete design");
    cout << "Parsed " << totalCases << " model-trace cases, " << totalFrames << " frames with geometry.hpp" << endl;
}
