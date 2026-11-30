// Whispryn: native Raspberry Pi PAN controller.
// AI and speech are provided by the existing Python dashboard.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <fstream>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <linux/i2c-dev.h>
#include <curl/curl.h>
#include <json-c/json.h>
#include <libusb-1.0/libusb.h>
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
volatile std::sig_atomic_t stop_requested = 0;
void on_signal(int) { stop_requested = 1; }
double CENTER=1866.44, RMIN=871.0, LMAX=2506.0;
constexpr double DEAD_BAND=3.0;

void require(bool ok,const std::string& msg) { if(!ok) throw std::runtime_error(msg); }
class PCA9685 {
  int fd=-1;
  uint8_t rd(uint8_t r) {
    require(::write(fd,&r,1)==1,"I2C register select failed");
    uint8_t v=0;
    require(::read(fd,&v,1)==1,"I2C read failed");
    return v;
  }
  void wr(uint8_t r,uint8_t v) {
    uint8_t b[2]={r,v};
    require(::write(fd,b,2)==2,"I2C write failed");
  }
public:
  PCA9685(){
    fd=::open("/dev/i2c-1",O_RDWR);
    require(fd>=0,"Cannot open /dev/i2c-1");
    require(ioctl(fd,I2C_SLAVE,0x40)==0,"Cannot select PCA9685 0x40");
    uint8_t pre=rd(0xFE);
    if(pre==0x1e) {
      // Global PWM changes are unsafe while any channel is active.
      for(int ch=0;ch<16;ch++)
        require((rd(uint8_t(0x09+4*ch))&0x10)!=0,
                "A PWM channel is active: cannot change global frequency");
      uint8_t mode=rd(0x00);
      require(!(mode&0x40),"External oscillator selected");
      uint8_t sleeping=(mode&0x7f)|0x10;
      wr(0x00,sleeping);
      std::this_thread::sleep_for(10ms);
      wr(0xfe,0x79);
      uint8_t awake=sleeping&~0x10;
      wr(0x00,awake);
      std::this_thread::sleep_for(10ms);
      wr(0x00,awake|0x80);
      pre=rd(0xfe);
      std::cout << "PCA9685 configured from default to 50 Hz\n";
    }
    require(pre==0x79,"PCA9685 is not configured for 50 Hz");
    // Enable auto-increment to write only channel 0 in one I2C message.
    wr(0x00,rd(0x00)|0x20);
    std::cout << "PCA9685 ready: PAN channel 0, nominal 50 Hz\n";
  }
  PCA9685(const PCA9685&)=delete;
  ~PCA9685(){ if(fd>=0) ::close(fd); }
  void pulse(double us) {
    require(us>=RMIN && us<=LMAX,"PAN limit violation");
    int ticks=int(std::lround(us*4096.0*50.0/1e6));
    uint8_t b[5]={0x06,0,0,uint8_t(ticks&255),uint8_t((ticks>>8)&15)};
    require(::write(fd,b,5)==5,"PAN I2C output failed");
  }
  void off(){ wr(0x09,0x10); } // Only PAN channel 0; never touch TILT.
};

struct Mic {
  libusb_context* ctx=nullptr;
  libusb_device_handle* handle=nullptr;
  Mic(){
    require(libusb_init(&ctx)==0,"libusb initialization failed");
    handle=libusb_open_device_with_vid_pid(ctx,0x2886,0x0018);
    require(handle!=nullptr,"ReSpeaker USB device not found or permission denied");
  }
  ~Mic(){ if(handle)libusb_close(handle); if(ctx)libusb_exit(ctx); }
  int angle(){
    unsigned char b[8]={0};
    int n=libusb_control_transfer(handle,0xc0,0,0xc0,21,b,8,250);
    if(n!=8) return -1;
    uint32_t v=uint32_t(b[0])|(uint32_t(b[1])<<8)|
               (uint32_t(b[2])<<16)|(uint32_t(b[3])<<24);
    int a=static_cast<int32_t>(v);
    return (0<=a && a<360)?a:-1;
  }
};

size_t callback(char* ptr,size_t size,size_t nmemb,void* p){
  auto* s=reinterpret_cast<std::string*>(p);
  s->append(ptr,size*nmemb);
  return size*nmemb;
}
class Dashboard {
  CURL* curl=nullptr;
public:
  Dashboard(){
    curl=curl_easy_init(); require(curl!=nullptr,"curl initialization failed");
    curl_easy_setopt(curl,CURLOPT_URL,"http://127.0.0.1:8765/api/status");
    curl_easy_setopt(curl,CURLOPT_WRITEFUNCTION,callback);
    curl_easy_setopt(curl,CURLOPT_TIMEOUT_MS,300L);
    curl_easy_setopt(curl,CURLOPT_CONNECTTIMEOUT_MS,150L);
    curl_easy_setopt(curl,CURLOPT_NOSIGNAL,1L);
  }
  ~Dashboard(){if(curl)curl_easy_cleanup(curl);}
  json_object* get(){
    std::string result;
    curl_easy_setopt(curl,CURLOPT_WRITEDATA,&result);
    CURLcode ec=curl_easy_perform(curl);
    if(ec!=CURLE_OK) return nullptr;
    json_object* doc=json_tokener_parse(result.c_str());
    return doc;
  }
};
json_object* field(json_object* j,const char* key){
  json_object* out=nullptr;
  if(j)json_object_object_get_ex(j,key,&out);
  return out;
}
int64_t number(json_object* j,const char* key,int64_t absent=-1){
  auto* p=field(j,key);
  return p?json_object_get_int64(p):absent;
}
double decimal(json_object* j,const char* key){
  auto* p=field(j,key);
  return p?json_object_get_double(p):0.0;
}
std::string str(json_object* j,const char* key){
  auto* p=field(j,key);
  return p?json_object_get_string(p):"";
}
double rfscore(json_object* j,int index){
  json_object* a=field(j,"rf");
  if(!a || json_object_get_type(a)!=json_type_array ||
     json_object_array_length(a)<4) return 0;
  return json_object_get_double(json_object_array_get_idx(a,index));
}

double limit(double us){return std::clamp(us,RMIN,LMAX);}
int error_from_90(int raw){return ((raw-90+540)%360)-180;}
std::string zone(int a){
  if(70<=a && a<=110)return "FRONT";
  if(a<=69 || a>=291)return "RIGHT";
  if(a<=249)return "LEFT";
  return "BACK";
}


// WHISPRYN TRACKING SAFETY V2
void load_pan_marks(){
  std::ifstream in("runtime/servo_marks.txt");
  require(bool(in),"Missing runtime/servo_marks.txt");
  double center=0,low=0,high=0,value;
  bool c=false,l=false,h=false;
  std::string axis,key;

  while(in >> axis >> key >> value){
    require(std::isfinite(value),"Invalid calibration number");
    if(axis!="PAN")continue;

    if(key=="center"){
      require(!c,"Duplicate PAN center");
      center=value;c=true;
    }else if(key=="low"){
      require(!l,"Duplicate PAN low");
      low=value;l=true;
    }else if(key=="high"){
      require(!h,"Duplicate PAN high");
      high=value;h=true;
    }else throw std::runtime_error("Invalid PAN mark");
  }

  require(in.eof(),"Invalid calibration file");
  require(c&&l&&h,"Incomplete PAN calibration");
  require(500<=low && low<center && center<high && high<=3500,
          "Unsafe PAN limits");

  CENTER=center;
  RMIN=low;
  LMAX=high;

  std::cout<<"LOADED PAN: center="<<CENTER
           <<" right="<<RMIN
           <<" left="<<LMAX<<" us\n";
}

struct ProgressGuard{
  bool pending=false,blocked=false;
  int previous_sign=0,previous_error=0,failures=0;
  double before=0,aim=0;
  Clock::time_point last_message=Clock::now()-10s;

  void clear(){
    pending=false;
    blocked=false;
    previous_sign=0;
    previous_error=0;
    failures=0;
  }
};


// WHISPRYN_TELEMETRY_V1: read-only dashboard observations.
// This does not touch the motor or control its movement.
constexpr const char* TELEMETRY_PATH="/dev/shm/whispryn_pan_telemetry.json";
struct LastSound {
  std::string label="NONE";
  int raw=-1, error=0;
  std::string zone="NONE";
  int64_t unix_ms=0, seq=0;
};
int64_t unix_millis(){
  using namespace std::chrono;
  return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}
void publish_pan_status(const std::atomic<double>& commanded,
                        const std::atomic<double>& target,
                        const std::atomic<bool>& awake,
                        const std::atomic<int>& raw,
                        const LastSound& last){
  json_object* j=json_object_new_object();
  auto add_s=[&](const char* k,const std::string& v){
    json_object_object_add(j,k,json_object_new_string(v.c_str()));
  };
  auto add_n=[&](const char* k,double v){
    json_object_object_add(j,k,json_object_new_double(v));
  };
  auto add_i=[&](const char* k,int64_t v){
    json_object_object_add(j,k,json_object_new_int64(v));
  };
  bool is_awake=awake.load();
  double pos=commanded.load(), aim=target.load();
  int current_raw=raw.load();
  add_i("updated_unix_ms",unix_millis());
  json_object_object_add(j,"awake",json_object_new_boolean(is_awake));
  add_s("state",is_awake?"TRACKING ON":"SLEEPING");
  add_n("pan_pwm_us",pos);
  add_n("pan_target_us",aim);
  add_n("pan_center_us",CENTER);
  add_n("pan_right_limit_us",RMIN);
  add_n("pan_left_limit_us",LMAX);
  add_s("motor_direction", !is_awake || std::abs(aim-pos)<1.0 ? "HOLD" :
                            aim>pos ? "LEFT" : "RIGHT");
  if(current_raw>=0 && current_raw<360){
    add_i("live_raw_deg",current_raw);
    add_i("live_graph_deg",(current_raw+180)%360);
  } else {
    json_object_object_add(j,"live_raw_deg",json_object_new_null());
    json_object_object_add(j,"live_graph_deg",json_object_new_null());
  }
  add_s("last_sound",last.label);
  add_s("last_zone",last.zone);
  add_i("event_seq",last.seq);
  add_i("event_unix_ms",last.unix_ms);
  if(last.raw>=0){
    add_i("event_raw_deg",last.raw);
    add_i("event_graph_deg",(last.raw+180)%360);
    add_i("event_error_deg",last.error);
  } else {
    for(const char* k:{"event_raw_deg","event_graph_deg","event_error_deg"})
      json_object_object_add(j,k,json_object_new_null());
  }
  // Single writer: only the main loop publishes status; atomic rename
  // prevents the Python dashboard from reading half-written JSON.
  const char* temp="/dev/shm/whispryn_pan_telemetry.json.tmp";
  std::ofstream out(temp,std::ios::binary|std::ios::trunc);
  if(out){
    out<<json_object_to_json_string_ext(j,JSON_C_TO_STRING_PLAIN);
    out.close();
    if(out) std::rename(temp,TELEMETRY_PATH);
  }
  json_object_put(j);
}

int main(int argc,char** argv){
  try {
    load_pan_marks();
    double speed=500, max_step=80, us_per_degree=5.0;
    for(int i=1;i<argc;i++){
      if(std::string(argv[i])=="--speed" && i+1<argc)
        speed=std::stod(argv[++i]);
      else if(std::string(argv[i])=="--max-step" && i+1<argc)
        max_step=std::stod(argv[++i]);
      else if(std::string(argv[i])=="--us-per-degree" && i+1<argc)
        us_per_degree=std::stod(argv[++i]);
      else throw std::runtime_error("Usage: ./whispryn_fast_pan [--speed 500] [--max-step 80] [--us-per-degree 5]");
    }
    require(speed>=100 && speed<=700,"Speed must be 100..700 us/s");
    require(max_step>=10 && max_step<=250,"Max step must be 10..250 us");
    require(us_per_degree>=1 && us_per_degree<=15,"Gain must be 1..15 us/deg");
    std::signal(SIGINT,on_signal);
    std::signal(SIGTERM,on_signal);
    int lockfd=::open("/tmp/whispryn-auto-pan.lock",O_CREAT|O_RDWR,0600);
    require(lockfd>=0 && flock(lockfd,LOCK_EX|LOCK_NB)==0,
            "Another PAN controller may be running");
    curl_global_init(CURL_GLOBAL_DEFAULT);
    Dashboard db;
    json_object* init=db.get();
    require(init!=nullptr,"Dashboard is not running");
    require(str(init,"status")=="Listening","Dashboard is not listening");
    int64_t frame=number(init,"frame_seq");
    int64_t wake=number(init,"wake_seq");
    int64_t sleep=number(init,"sleep_seq");
    json_object_put(init);
    require(frame>=0 && wake>=0 && sleep>=0,
            "Dashboard needs frame_seq, wake_seq and sleep_seq");
    Mic mic;
    require(mic.angle()>=0,"No valid ReSpeaker direction");
    PCA9685 pan;
    std::cout << "Confirm PAN is PHYSICALLY centered, externally powered servos supervised.\n";
    std::cout << "Type CENTERED: " << std::flush;
    std::string answer;
    require(bool(std::getline(std::cin,answer)) && answer=="CENTERED",
            "Cancelled; PAN not armed");
    pan.pulse(CENTER);
    std::atomic<double> commanded{CENTER},target{CENTER};
    LastSound last_sound;
    auto last_telemetry=Clock::now()-2s;
    std::atomic<int> raw_angle{-1};
    std::atomic<int64_t> angle_timestamp_ms{0};
    std::atomic<bool> running{true},awake{false};
    auto ms=[]()->int64_t{
      return std::chrono::duration_cast<std::chrono::milliseconds>(
          Clock::now().time_since_epoch()).count();
    };
    std::thread sensor([&]{
      while(running && !stop_requested){
        int a=mic.angle();
        if(a>=0){raw_angle=a;angle_timestamp_ms=ms();}
        else raw_angle=-1;
        std::this_thread::sleep_for(30ms);
      }
    });
    std::thread motor([&]{
      try {
        auto next=Clock::now();
        while(running && !stop_requested){
          next+=20ms;
          double pos=commanded.load();
          double aim=awake?target.load():pos;
          double d=std::clamp(aim-pos,-speed*0.020,speed*0.020);
          if(std::abs(d)>=0.25){
            double newpos=limit(pos+d);
            pan.pulse(newpos);
            commanded=newpos;
          }
          std::this_thread::sleep_until(next);
        }
      } catch(const std::exception& e){
        std::cerr << "MOTOR ERROR: " << e.what() << "\n";
        stop_requested=1;
      }
    });
    std::cout << "NATIVE C++ PAN ACTIVE; initially ASLEEP.\n"
              << "Say HEY to enable, SLEEP to disable. Ctrl+C to stop.\n"
              << "Speed=" << speed << "us/s max step=" << max_step
              << "us gain=" << us_per_degree << "us/degree\n";
    ProgressGuard guard;
    publish_pan_status(commanded,target,awake,raw_angle,last_sound);
    bool clap_armed=true;
    auto last_clap=Clock::now()-10s;
    auto last_whistle=Clock::now()-10s;
    int failures=0;
    while(!stop_requested){
      json_object* doc=db.get();
      if(!doc){
        if(++failures>=3 && awake.exchange(false)){
          target=commanded.load();
          std::cout << "DASHBOARD LOST => tracking disabled\n";
        }
        std::this_thread::sleep_for(50ms);continue;
      }
      failures=0;
      int64_t new_wake=number(doc,"wake_seq"),new_sleep=number(doc,"sleep_seq");
      if(new_wake<0 || new_sleep<0 || str(doc,"status")!="Listening"){
        awake=false; target=commanded.load();
        json_object_put(doc);std::this_thread::sleep_for(50ms);continue;
      }
      int64_t nf=number(doc,"frame_seq");
      // A dashboard restart resets counters; never mistake that for HEY.
      if(nf>=0 && nf<frame){
        frame=nf; wake=new_wake; sleep=new_sleep;
        awake=false; target=commanded.load();
        std::cout << "DASHBOARD RESTARTED => TRACKING OFF\n";
        json_object_put(doc);
        std::this_thread::sleep_for(50ms);continue;
      }
      bool sleep_changed=(new_sleep!=sleep);
      bool wake_changed=(new_wake!=wake);
      sleep=new_sleep; wake=new_wake;
      if(sleep_changed){
        awake=false; target=commanded.load();guard.clear();
        std::cout << "SLEEP => TRACKING OFF\n";
      }else if(wake_changed && !awake.load()){
        awake=true;guard.clear();
        std::cout << "HEY => TRACKING ON\n";
      }
      if(nf!=frame && nf>=0){
        frame=nf;
        double rms=decimal(doc,"rms");
        if(rms<0.003)clap_armed=true;
        std::string label=str(doc,"rf_name");
        double cs=rfscore(doc,1),ws=rfscore(doc,3);
        auto now=Clock::now();
        bool clap=(label=="clap" && cs>=0.40 && rms>=0.006 &&
                   clap_armed && now-last_clap>350ms);
        bool whistle=(label=="whistle" && ws>=0.55 && rms>=0.006 &&
                      now-last_whistle>180ms);
        if(awake && !sleep_changed && (clap||whistle)){
          if(clap){clap_armed=false;last_clap=now;}
          if(whistle)last_whistle=now;
          int a=raw_angle.load();
          bool fresh=a>=0 && ms()-angle_timestamp_ms.load()<180;
          if(fresh){
            int error=error_from_90(a);
            std::string z=zone(a);
            // Record the last sound actually accepted by the AI gate.
            last_sound.label=label;
            last_sound.raw=a;
            last_sound.zone=z;
            last_sound.error=error;
            last_sound.unix_ms=unix_millis();
            ++last_sound.seq;
            if(z=="BACK" || std::abs(error)<=DEAD_BAND){
              target=commanded.load();
              guard.pending=false;
              if(z!="BACK")guard.clear();

              std::cout<<label<<" RAW="<<a
                       <<(z=="BACK" ?
                          " BACK=>HOLD\n" :
                          " ALIGNED=>HOLD\n");
            }else{
              int sign=(error>0)?1:-1;
              double here=commanded.load();
              double remaining=target.load()-here;

              // Allow immediate reversal for an opposite-side sound.
              if(guard.previous_sign!=0 &&
                 sign!=guard.previous_sign)
                guard.clear();

              if(guard.blocked){
                if(now-guard.last_message>2s){
                  std::cout
                    <<"TRACKING PAUSED: no convergence or PAN limit. "
                    <<"Say SLEEP then HEY to reset, "
                    <<"or present sound from opposite side.\n";
                  guard.last_message=now;
                }
              }else if(remaining*sign>5.0){
                // Previous motor correction still running.
                // Do not accumulate more same-direction movement.
              }else{
                if(guard.pending){
                  int improvement=
                      guard.previous_error-std::abs(error);

                  if(std::abs(guard.aim-guard.before)>=30 &&
                     std::abs(error)>15){
                    if(improvement<3)++guard.failures;
                    else guard.failures=0;
                  }else guard.failures=0;

                  guard.pending=false;

                  if(guard.failures>=2){
                    guard.blocked=true;
                    target=here;

                    std::cout
                      <<"NO CONVERGENCE: RAW="<<a
                      <<" ERROR="<<error
                      <<"deg; further movement paused.\n";
                  }
                }

                if(!guard.blocked){
                  double shift=std::clamp(
                    us_per_degree*error,
                    -max_step,max_step
                  );

                  double next=limit(here+shift);

                  if(std::abs(next-here)<1.0){
                    guard.blocked=true;
                    target=here;
                    std::cout<<label
                             <<" AT_PAN_LIMIT "<<here
                             <<"us => HOLD\n";
                  }else{
                    guard.pending=true;
                    guard.previous_sign=sign;
                    guard.previous_error=std::abs(error);
                    guard.before=here;
                    guard.aim=next;
                    target=next;

                    std::cout<<label
                             <<" RAW="<<a
                             <<"deg ZONE="<<z
                             <<" ERROR="<<error
                             <<"deg TARGET="<<next
                             <<"us REQUEST="<<(next-here)
                             <<"us MOVE="
                             <<(shift>0?"LEFT":"RIGHT")
                             <<"\n";
                  }
                }
              }
            }
          } else std::cout << label << " detected; DOA not fresh => HOLD\n";
        }
      }
      json_object_put(doc);
      if(Clock::now()-last_telemetry>=100ms){
        publish_pan_status(commanded,target,awake,raw_angle,last_sound);
        last_telemetry=Clock::now();
      }
      std::this_thread::sleep_for(50ms);
    }
    running=false;
    awake=false;
    target=commanded.load();
    sensor.join();motor.join();
    pan.off();
    std::remove(TELEMETRY_PATH);
    ::close(lockfd);
    curl_global_cleanup();
    std::cout << "Stopped. PAN PWM OFF; TILT unchanged.\n";
  } catch(const std::exception& e){
    std::cerr << "STOPPED: "<<e.what()<<"\n";
    return 1;
  }
}
