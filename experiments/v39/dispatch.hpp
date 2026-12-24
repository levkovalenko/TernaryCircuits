// Plan entries are indexed by (output rows, input groups of 128).
enum Route39 { BASE17, BLOCK25, FAST35, JOINT38, HYBRID39 };
static bool custom39(){
    static const bool result=mode()==W20 && (!strcmp(std::getenv("TC17"),"hybrid39") ||
                                           !strcmp(std::getenv("TC17"),"auto40"));
    return result;
}
struct Plan39 {
    struct Entry { int rows,ng,route; };
    Entry entries[8]{};
    bool single;
    Plan39():single(!strcmp(std::getenv("TC17"),"hybrid39")){
        if(single) return;
        auto path=std::getenv("TC40_PLAN");
        GGML_ASSERT(path);
        FILE *f=fopen(path,"r");
        GGML_ASSERT(f);
        for(auto &e:entries){
            GGML_ASSERT(fscanf(f,"%d %d %d",&e.rows,&e.ng,&e.route)==3);
            GGML_ASSERT(e.route>=BASE17 && e.route<=HYBRID39);
        }
        fclose(f);
    }
};
static Route39 select39(int rows,int ng){
    static const Plan39 plan;
    if(plan.single) return HYBRID39;
    for(auto &e:plan.entries) if(e.rows==rows && e.ng==ng) return Route39(e.route);
    GGML_ABORT("Unknown Bonsai shape %d x %d",rows,ng);
}
