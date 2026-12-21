#version 330
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_grid;
uniform int native_volume;
uniform sampler3D material;
uniform sampler3D displacement;
uniform mat4 view_proj;
uniform mat4 light_vp;
uniform mat4 model;
uniform int kind;
uniform sampler2D field;
uniform vec2 centre;
uniform vec2 pad_size;
uniform float pad_base;
out vec3 point;
out vec3 normal;
out vec4 shadow_pos;
out vec3 local;
void main(){
    if(kind==8){
        local=vec3(in_pos.x,in_normal.x,in_pos.z);
        gl_Position=view_proj*model*vec4(in_pos,1.);
        return;
    }
    vec3 p=in_pos;
    vec3 n=in_normal;
    local = in_pos;
    if(kind>=4 && kind<=6 && native_volume==1){
        p+=texture(displacement,in_grid).xyz;
        mat3 rest, deformed;
        vec3 scale=vec3(textureSize(material,0));
        for(int i=0;i<3;i++){
            vec3 s=vec3(0.);
            s[i]=0.5/scale[i];
            rest[i]=texture(material,in_grid+s).xyz-texture(material,in_grid-s).xyz;
            deformed[i]=rest[i]+texture(displacement,in_grid+s).xyz-texture(displacement,in_grid-s).xyz;
        }
        n=transpose(inverse(deformed))*(transpose(rest)*n);
    }else if(kind>=4 && kind<=6){
        vec2 uv=(p.xy-centre)/pad_size+0.5;
        vec2 shape=vec2(textureSize(field,0));
        uv=(uv*(shape-1.0)+0.5)/shape;
        float u=texture(field,uv).r;
        if(kind==6){
            vec2 stepUV=1.0/shape;
            vec2 stepXY=pad_size/(shape-1.0);
            vec2 dx=vec2(stepUV.x,0.);
            vec2 dy=vec2(0.,stepUV.y);
            n.x+=(texture(field,uv+dx).r-texture(field,uv-dx).r)/(2.*stepXY.x);
            n.y+=(texture(field,uv+dy).r-texture(field,uv-dy).r)/(2.*stepXY.y);
        }
        // Internal organ is a schematic. Only the pad surface displacement is recorded exactly.
        p.z-=u*(kind==4?0.45:smoothstep(0.,0.003,p.z-pad_base));
    }
    point=(model*vec4(p,1.)).xyz;
    normal=mat3(model)*normalize(n);
    shadow_pos=light_vp*vec4(point,1.);
    gl_Position=view_proj*vec4(point,1.);
}
