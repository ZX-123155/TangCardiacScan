#version 330
uniform int kind;
uniform vec3 eye;
uniform vec3 sun;
uniform sampler2DShadow shadow_map;
uniform vec3 base_color;
uniform vec2 centre;
uniform vec3 body_center;
uniform vec3 tip;
uniform int shadow_pass;
uniform int section;
uniform sampler2D fan_echo;
uniform vec2 fan_size;
uniform mat4 in_probe;
in vec3 normal;
in vec3 point;
in vec4 shadow_pos;
in vec3 local;
out vec4 frag;
const vec2 offsets[12]=vec2[12](vec2(-.62,-.43),vec2(.41,-.53),vec2(-.79,.4),vec2(.59,.55),
    vec2(-.1,-.92),vec2(.96,-.13),vec2(-.83,-.12),vec2(.23,.95),
    vec2(-.33,.09),vec2(.29,.14),vec2(.08,-.25),vec2(-.15,.55));
float lightVisibility(vec3 n){
    vec3 sc=shadow_pos.xyz/shadow_pos.w*.5+.5;
    if(any(lessThan(sc,vec3(0.)))||any(greaterThan(sc,vec3(1.)))) return 1.;
    float bias=.00049+.00122*(1.-max(dot(n,sun),0.));
    float radius=kind==1?.0045:.00125;
    float result=0.;
    for(int i=0;i<12;i++){
        result+=texture(shadow_map,vec3(sc.xy+offsets[i]*radius,sc.z-bias));
    }
    return result/12.;
}
float lineGrid(vec2 p){
    vec2 w=max(fwidth(p),vec2(.00001));
    vec2 t=abs(fract(p+.5)-.5)/w;
    return 1.-smoothstep(.23,1.05,min(t.x,t.y));
}
void main(){
    if(shadow_pass==1){frag=vec4(1.);return;}
    if(kind==8){
        float width=max(fwidth(local.y),.000001);
        float edge=1.-smoothstep(.35*width,1.15*width,local.y);
        float strength=.20+.16*(1.-smoothstep(.0,.16,local.z));
        vec2 uv=local.xz/fan_size+vec2(.5,0.);
        if(all(greaterThanEqual(uv,vec2(0.))) && all(lessThanEqual(uv,vec2(1.)))
          && texture(fan_echo,uv).r>.002){
            strength=.10;
            edge*=.09;
        }
        frag=vec4(mix(vec3(.87,.65,.47),vec3(1.,.89,.72),edge),strength+.36*edge);
        return;
    }
    float off=0.;
    if (section==1){
        if(kind==7){
            vec2 uv=local.xz/fan_size+vec2(.5,0.);
            float b=texture(fan_echo,uv).r;
            if(b<.002) discard;
            vec3 col=mix(vec3(.03,.22,.35),vec3(.73,.99,1.),smoothstep(.17,.70,b));
            frag=vec4(col,.53);
            return;
        }
        if(kind>=4){
            off=(in_probe*vec4(point,1.)).y;
            if(off*(in_probe*vec4(eye,1.)).y>0.) discard;
        }
    }
    vec3 n=normalize(normal);
    vec3 v=normalize(eye-point);
    if(kind>=5 && dot(n,v)<0.) discard;
    n=faceforward(n,-v,n);
    vec3 base=pow(base_color,vec3(2.2));
    float facing=clamp(dot(n,v),0.,1.);
    float fres=pow(1.-facing,4.);
    float light=max(0.,dot(n,sun));
    vec3 h=normalize(v+sun);
    float vis=lightVisibility(n);
    float ao=1.;
    if(kind==1){
        vec2 p=point.xy;
        vec2 d=abs(p-body_center.xy)-vec2(.126,.096);
        float pad=length(max(d,vec2(0.)));
        ao*=1.-.55*exp(-pad*38.);
        ao*=1.-.58*exp(-max(0.,length(p)-.099)*48.);
        base*=1.-.095*lineGrid(p/.05);
        base*=1.-.10*lineGrid(p/.25);
        base=mix(base,vec3(.07,.11,.14),.30);
        float vignette=length(p-vec2(.14,-.10));
        base*=1.24/(1.+1.8*vignette*vignette);
        base*=.83+.12*lineGrid(p/.05);
        base*=1.-.38*smoothstep(.45,1.8,vignette);
        base+=vec3(.007,.017,.027)*smoothstep(.60,2.,vignette);
        vec2 cell=(fract(p/.05+.5)-.5)*.05;
        float c=length(cell);
        float s=max(fwidth(c),.00015);
        base*=mix(.54,1.,smoothstep(.00135-s,.00135+s,c));
    }
    vec3 sky=mix(vec3(.33,.37,.45),vec3(.93,1.,1.12),n.z*.5+.5);
    float bounce=max(0.,dot(n,normalize(vec3(-.25,.86,.2))));
    float spec=pow(max(dot(n,h),0.),kind==3?88.:38.);
    vec3 metal=reflect(-v,n);
    float panel=smoothstep(.46,.56,metal.z)-smoothstep(.82,.95,metal.z);
    float boxlight=pow(max(0.,dot(metal,normalize(vec3(-.5,.6,.3)))),7.);
    vec3 color=base*(.55*sky+.05+.58*light*vis+.18*bounce);
    if(kind==3){
        color+=vec3(.094,.105,.118)*(panel*.33+boxlight*.43+fres*.52);
        color+=base*(panel*.18+boxlight*.12);
    }
    color+=vec3(.85,.92,1.)*fres*(kind==1?.002:.043);
    color+=vec3(1.,.96,.87)*spec*vis*(kind==3?.45:.12);
    color*=ao;
    float opacity=1.;
    if(kind>=5){
        float spot=exp(-dot(point-tip,point-tip)*1800.);
        vec3 gel=base*(.65+.33*max(0.,n.z)+.2*light);
        color=mix(color,gel,.31)+vec3(.19*pow(fres,.6));
        color*=.77+.26*smoothstep(.032,.143,local.z);
        color+=vec3(.33)*pow(max(dot(n,h),0.),70.);
        color*=1.-spot*.36;
        color*=1.-.45*exp(-pow(max(length(point-tip)-.013,0.)/.008,2.));
        if (kind==6) color+=vec3(.22,.20,.18)*smoothstep(.57,.7,metal.z);
        if (kind==5) color*=.62+.27*abs(n.x);
        opacity=clamp((kind==6?.50:.42)+.4*fres+.10*spec,.42,.96);
    }
    if(kind==4){
        color*=vec3(1.1,.48,.42)*(.56+1.6*max(dot(n,normalize(vec3(-.6,-.35,.53))),0.));
        color+=.10*pow(max(0.,dot(n,h)),44.)*vec3(1.,.75,.62);
    }
    color=color/(1.+.48*max(color-.42,vec3(0.)));
    vec3 out_rgb=pow(max(color,vec3(.001)),vec3(1./2.2));
    if(section==1 && kind>=4){
        float outline=1.-smoothstep(.00035,.0017,abs(off));
        out_rgb=mix(out_rgb,kind==4?vec3(.98,.69,.31):vec3(.82,.91,.96),outline);
        opacity=max(opacity,outline);
    }
    frag=vec4(out_rgb,opacity);
}
